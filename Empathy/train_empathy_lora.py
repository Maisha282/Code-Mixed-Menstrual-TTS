"""
Step 6 — self-distillation LoRA: learn empathetic prosody IN the representation.

Frozen Spark-TTS Qwen LM + LoRA adapter + 5 new register tokens. The adapter learns to
emit the EMPATHETIC semantic-token sequences (PSOLA-distilled targets from Step 5),
conditioned on a register token, from the fixed speaker's global tokens. Base weights
frozen; only LoRA matrices + the new register-token embedding rows train (rest of the
embedding is gradient-masked so neutral behaviour and speaker identity are preserved).

Training sequence per example (loss only on the semantic tokens + <|im_end|>):
  <|task_tts|><|start_content|>{text}<|end_content|>
  <|start_global_token|>{global}<|end_global_token|>{<|reg_R|>}
  <|start_semantic_token|>{empathetic semantic tokens}<|im_end|>

    python train_empathy_lora.py --epochs 12 --bs 2 --lr 1e-4   # paper: 8-12 epochs, best-val checkpoint kept
"""
import sys, json, argparse, math
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader
import config as C

SPARK = C.SPARK_DIR
sys.path.insert(0, str(SPARK / "Spark-TTS")); sys.path.insert(0, str(SPARK / "assets"))
DATA = C.HERE / "results" / "distill" / "data.jsonl"
ADAPTER_OUT = C.HERE / "results" / "distill" / "adapter"
REG_TOKENS = ["<|reg_compassion|>", "<|reg_reassurance|>", "<|reg_neutral|>",
              "<|reg_alert|>", "<|reg_encouragement|>"]
REG2TOK = {"compassion": "<|reg_compassion|>", "reassurance": "<|reg_reassurance|>",
           "neutral": "<|reg_neutral|>", "alert": "<|reg_alert|>", "encouragement": "<|reg_encouragement|>"}


def build_str(text, global_ids, reg, semantic):
    g = "".join(f"<|bicodec_global_{i}|>" for i in global_ids)
    s = "".join(f"<|bicodec_semantic_{i}|>" for i in semantic)
    return (f"<|task_tts|><|start_content|>{text}<|end_content|>"
            f"<|start_global_token|>{g}<|end_global_token|>{REG2TOK[reg]}"
            f"<|start_semantic_token|>{s}<|im_end|>")


class DistillDS(Dataset):
    def __init__(self, rows, tok, sem_start_id, max_len=1400):
        self.ex = []
        for r in rows:
            full = build_str(r["text"], r["global_ids"], r["register"], r["target_semantic"])
            ids = tok(full, return_tensors="pt").input_ids[0]
            if len(ids) > max_len: continue
            labels = ids.clone()
            # mask everything up to and INCLUDING <|start_semantic_token|>
            pos = (ids == sem_start_id).nonzero()
            if len(pos) == 0: continue
            labels[: int(pos[0]) + 1] = -100
            self.ex.append((ids, labels))

    def __len__(self): return len(self.ex)
    def __getitem__(self, i): return self.ex[i]


def collate(batch, pad_id):
    m = max(len(x[0]) for x in batch)
    input_ids, labels, attn = [], [], []
    for ids, lab in batch:
        p = m - len(ids)
        input_ids.append(torch.cat([ids, torch.full((p,), pad_id)]))
        labels.append(torch.cat([lab, torch.full((p,), -100)]))
        attn.append(torch.cat([torch.ones(len(ids)), torch.zeros(p)]))
    return (torch.stack(input_ids).long(), torch.stack(labels).long(), torch.stack(attn).long())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=32)   # alpha = 2*rank (released adapter: r=32, alpha=64)
    args = ap.parse_args()

    from cli.SparkTTS import SparkTTS
    from peft import LoraConfig, get_peft_model
    tts = SparkTTS(SPARK, device=torch.device("cuda"))
    model, tok = tts.model, tts.tokenizer

    # add register tokens, init new rows to embedding mean (stable)
    n_added = tok.add_special_tokens({"additional_special_tokens": REG_TOKENS})
    model.resize_token_embeddings(len(tok))
    reg_ids = [tok.convert_tokens_to_ids(t) for t in REG_TOKENS]
    with torch.no_grad():
        emb = model.get_input_embeddings().weight
        mean_vec = emb[: -len(REG_TOKENS)].mean(0)
        for rid in reg_ids: emb[rid] = mean_vec.clone()
    sem_start_id = tok.convert_tokens_to_ids("<|start_semantic_token|>")
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.convert_tokens_to_ids("<|im_end|>")

    cfg = LoraConfig(r=args.rank, lora_alpha=args.rank * 2, lora_dropout=0.05, bias="none",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                     modules_to_save=["embed_tokens"], task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)

    # gradient mask: only the NEW register rows in embed_tokens may change
    emb_w = model.get_input_embeddings().weight
    reg_id_t = torch.tensor(reg_ids, device=emb_w.device)
    def mask_grad(grad):
        m = torch.zeros_like(grad); m[reg_id_t] = 1.0; return grad * m
    emb_w.register_hook(mask_grad)

    import random as _rnd
    rows = [json.loads(l) for l in open(DATA, encoding="utf-8")]
    _rnd.Random(0).shuffle(rows)
    nval = max(1, int(0.05 * len(rows)))                      # 5% held-out for val loss
    val_rows, tr_rows = rows[:nval], rows[nval:]
    ds = DistillDS(tr_rows, tok, sem_start_id)
    vds = DistillDS(val_rows, tok, sem_start_id)
    dl = DataLoader(ds, batch_size=args.bs, shuffle=True, collate_fn=lambda b: collate(b, pad_id))
    vdl = DataLoader(vds, batch_size=args.bs, shuffle=False, collate_fn=lambda b: collate(b, pad_id))
    print(f"train {len(ds)} / val {len(vds)} examples | reg tokens added: {n_added}")
    model.print_trainable_parameters()

    @torch.no_grad()
    def val_loss():
        model.eval(); tot = 0.0; nb = 0
        for input_ids, labels, attn in vdl:
            out = model(input_ids=input_ids.cuda(), attention_mask=attn.cuda(), labels=labels.cuda())
            tot += out.loss.item(); nb += 1
        model.train(); return tot / max(nb, 1)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    total = args.epochs * len(dl)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total)
    ADAPTER_OUT.mkdir(parents=True, exist_ok=True)
    best_val = float("inf"); best_ep = 0
    model.train(); step = 0
    for ep in range(args.epochs):
        run = 0.0
        for input_ids, labels, attn in dl:
            input_ids, labels, attn = input_ids.cuda(), labels.cuda(), attn.cuda()
            out = model(input_ids=input_ids, attention_mask=attn, labels=labels)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step(); sched.step(); opt.zero_grad(); step += 1; run += out.loss.item()
        vl = val_loss()
        tag = ""
        if vl < best_val:                                    # save BEST-val adapter (early-stop style)
            best_val, best_ep = vl, ep + 1
            model.save_pretrained(str(ADAPTER_OUT)); tag = "  <-- best (saved)"
        print(f"epoch {ep+1}: train {run/len(dl):.4f} | val {vl:.4f}{tag}", flush=True)
    tok.save_pretrained(str(ADAPTER_OUT))
    print(f"\nBEST val epoch = {best_ep} (val {best_val:.4f}); adapter saved -> {ADAPTER_OUT}")


if __name__ == "__main__":
    main()
