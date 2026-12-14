"""
Step 6 (VoxCPM) — empathy LoRA trainer (adapted from the VoxCPM training module).
Bakes the frozen domain LoRA into the base, then trains a FRESH empathy LoRA on the
self-distilled {audio=PSOLA'd, text} manifest via the diffusion loss. Base untouched;
new adapter saved to a NEW folder (../Model_VoxCPM_empathy/).

    python train_vox_empathy.py --manifest empathy_data/manifest_compassion.jsonl --epochs 4 --smoke
"""
import sys, json, argparse, math
from pathlib import Path
import torch

ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(ROOT / "VoxCPM" / "src"))
sys.path.insert(0, str(ROOT))

from voxcpm.model.voxcpm import VoxCPMModel, LoRAConfig
from voxcpm.modules.layers.lora import LoRALinear
from voxcpm.training import load_audio_text_datasets, build_dataloader, BatchProcessor, Accelerator

BASE = str(ROOT)
DOMAIN_LORA = ROOT / "lora"
OUT_DEFAULT = ROOT.parent / "Model_VoxCPM_empathy"


def merge_domain_and_reset(model):
    """Bake domain LoRA into base weights, then reset lora_A/B to a fresh (empathy) adapter."""
    n = 0
    for m in model.modules():
        if isinstance(m, LoRALinear) and getattr(m, "r", 0) > 0 and m.lora_A is not None:
            with torch.no_grad():
                delta = (m.lora_B @ m.lora_A) * float(m.scaling)
                m.weight.data += delta.to(m.weight.dtype)          # domain -> base
                torch.nn.init.kaiming_uniform_(m.lora_A, a=math.sqrt(5)); m.lora_B.zero_()  # fresh empathy
            n += 1
    print(f"merged domain LoRA into base + reset {n} adapters (fresh empathy LoRA)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--smoke", action="store_true", help="1 batch, 2 steps, no save")
    args = ap.parse_args()

    lora_cfg = LoRAConfig(enable_lm=True, enable_dit=True, enable_proj=False, r=32, alpha=16)
    print("loading VoxCPM (training mode) + domain LoRA ...")
    model = VoxCPMModel.from_local(BASE, optimize=False, training=True, lora_config=lora_cfg)
    model.load_lora_weights(str(DOMAIN_LORA))
    merge_domain_and_reset(model)
    for nme, p in model.named_parameters():
        p.requires_grad = ("lora_" in nme)
    ntr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable (empathy LoRA) params: {ntr:,}")
    device = torch.device("cuda")
    model = model.to(device=device, dtype=torch.bfloat16)                       # main model bf16
    model.audio_vae = model.audio_vae.to(device=device, dtype=torch.float32)    # VAE stays fp32
    model.train()

    tok = model.text_tokenizer
    train_ds, _ = load_audio_text_datasets(args.manifest, "")
    def add_ids(ex): ex["text_ids"] = list(map(int, tok(ex["text"]))) + [101]; return ex
    train_ds = train_ds.map(add_ids)
    print(f"train examples: {len(train_ds)}")

    acc = Accelerator(amp=False)
    dl = build_dataloader(train_ds, accelerator=acc, batch_size=args.bs, num_workers=0)
    bp = BatchProcessor(config=model.config, audio_vae=model.audio_vae, dataset_cnt=1, device=device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)

    step = 0
    for ep in range(args.epochs):
        run = 0.0; nb = 0
        FWD_KEYS = ["text_tokens", "text_mask", "audio_feats", "audio_mask", "loss_mask", "position_ids", "labels"]
        for batch in dl:
            packed = bp(batch)
            out = model.forward(**{k: packed[k] for k in FWD_KEYS})
            loss = out["loss/diff"] + out["loss/stop"]
            acc.backward(loss)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            acc.step(opt); opt.zero_grad(); step += 1; run += float(loss); nb += 1
            if step % 10 == 0 or args.smoke:
                print(f"  ep{ep+1} step{step} loss={float(loss):.4f} (diff={float(out['loss/diff']):.4f} stop={float(out['loss/stop']):.4f})", flush=True)
            if args.smoke and step >= 2:
                print("SMOKE OK — forward+backward works."); return
        print(f"epoch {ep+1}: mean loss {run/max(nb,1):.4f}", flush=True)

    outdir = Path(args.out); outdir.mkdir(parents=True, exist_ok=True)
    # name the adapter by register (manifest_<reg>.jsonl -> <reg>_lora.pt)
    stem = Path(args.manifest).stem
    reg = stem.replace("manifest_", "") if stem.startswith("manifest_") else stem
    fname = f"{reg}_lora.pt"
    torch.save(model.get_lora_state_dict(), outdir / fname)
    print(f"saved empathy LoRA -> {outdir/fname}")


if __name__ == "__main__":
    main()
