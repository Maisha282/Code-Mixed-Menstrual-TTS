"""
Step 7 (Spark-TTS) — generate speech with the empathy LoRA (empathy learned IN the representation).

Loads the frozen domain Spark-TTS + the trained LoRA adapter + register tokens. Conditions on the
fixed speaker's global tokens g* + a register token, generates semantic tokens (shaped by the
adapter toward the register's prosody) and detokenizes to the speaker's voice.
No signal processing at inference — the empathy is in the weights.

    python generate_lora.py --text "..." --register compassion --ref speaker.wav --out out.wav
    python generate_lora.py --text "..." --register auto --ref speaker.wav     # gate -> router -> adapter
    python generate_lora.py --batch holdout.jsonl --ref speaker.wav            # {id,text,register} per line

--register auto follows Algorithm 1 of the Appendix: the register gate predicts each sentence's
register; registers in the bypass set B = {neutral, alert} are rendered by the frozen domain
model (adapter disabled), all others by the empathy adapter.
"""
import sys, re, json, argparse, contextlib
from pathlib import Path
import numpy as np, soundfile as sf, torch
import config as C

SPARK = C.SPARK_DIR
sys.path.insert(0, str(SPARK / "Spark-TTS")); sys.path.insert(0, str(SPARK / "assets"))
REF = str(C.HERE / "references" / "speaker_16k.wav")   # fixed speaker clip (16 kHz); override with --ref
ADAPTER = C.HERE / "results" / "distill" / "adapter"
REG2TOK = {"compassion": "<|reg_compassion|>", "reassurance": "<|reg_reassurance|>",
           "neutral": "<|reg_neutral|>", "alert": "<|reg_alert|>", "encouragement": "<|reg_encouragement|>"}
BYPASS = {"neutral", "alert"}   # Algorithm 1: these registers keep the neutral (domain-model) delivery
SILENCE = 0.25                  # seconds between sentences in --register auto


def load(scale=1.0, ref=REF):
    from cli.SparkTTS import SparkTTS
    from peft import PeftModel
    tts = SparkTTS(SPARK, device=torch.device("cuda"))
    # tokenizer with register tokens (saved in adapter dir) + resize, then attach adapter
    from transformers import AutoTokenizer
    tts.tokenizer = AutoTokenizer.from_pretrained(str(ADAPTER))
    tts.model.resize_token_embeddings(len(tts.tokenizer))
    tts.model = PeftModel.from_pretrained(tts.model, str(ADAPTER))
    if abs(scale - 1.0) > 1e-6:                    # amplify empathy delta at inference
        from peft.tuners.lora import LoraLayer
        for m in tts.model.modules():
            if isinstance(m, LoraLayer):
                for k in m.scaling: m.scaling[k] *= scale
    tts.model.eval()
    g51, _ = tts.audio_tokenizer.tokenize(ref)
    return tts, g51


@torch.no_grad()
def gen(tts, g51, text, register, temperature=0.8, seed=1234):
    """register=None renders the frozen domain model (adapter disabled, no register token)."""
    from tts_utils import tokens_for_chunk
    gtoks = "".join(f"<|bicodec_global_{int(i)}|>" for i in g51.squeeze().tolist())
    reg_tok = REG2TOK[register] if register is not None else ""
    prompt = (f"<|task_tts|><|start_content|>{text}<|end_content|>"
              f"<|start_global_token|>{gtoks}<|end_global_token|>{reg_tok}"
              f"<|start_semantic_token|>")
    inp = tts.tokenizer([prompt], return_tensors="pt").to(tts.model.device)
    eos = tts.tokenizer.convert_tokens_to_ids("<|im_end|>")
    torch.manual_seed(seed)
    ctx = tts.model.disable_adapter() if register is None else contextlib.nullcontext()
    with ctx:
        out = tts.model.generate(**inp, max_new_tokens=tokens_for_chunk(text), do_sample=True,
                                 top_k=50, top_p=0.95, temperature=temperature,
                                 repetition_penalty=1.15, eos_token_id=eos)
    gen_ids = out[0][len(inp.input_ids[0]):]
    txt = tts.tokenizer.decode(gen_ids, skip_special_tokens=True)
    sem = [int(t) for t in re.findall(r"bicodec_semantic_(\d+)", txt)]
    if not sem:
        return np.zeros(C.SAMPLE_RATE, dtype=np.float32)
    w = tts.audio_tokenizer.detokenize(g51.squeeze(0), torch.tensor(sem).long().unsqueeze(0).to(tts.model.device))
    return np.asarray(w, np.float32)


def synthesize_auto(tts, g51, text, gate):
    """Algorithm 1 inference: gate each sentence, bypass B, otherwise apply the empathy adapter."""
    from tts_utils import split_sentences
    parts, routes = [], []
    for sent in split_sentences(text):
        register, intensity = gate(sent)
        routed = None if register in BYPASS else register
        routes.append((register, intensity, "bypass" if routed is None else "adapter"))
        parts.append(gen(tts, g51, sent, routed))
        parts.append(np.zeros(int(SILENCE * C.SAMPLE_RATE), dtype=np.float32))
    return (np.concatenate(parts[:-1]) if parts else np.zeros(C.SAMPLE_RATE, np.float32)), routes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text"); ap.add_argument("--register", default="compassion",
                    help="one of %s, or 'auto' (register gate + bypass)" % ", ".join(REG2TOK))
    ap.add_argument("--ref", default=REF, help="16 kHz reference clip of the fixed speaker g*")
    ap.add_argument("--out", default="lora_out.wav")
    ap.add_argument("--batch")  # jsonl of {id,text,register} -> writes <outdir>/{id}.wav
    ap.add_argument("--scale", type=float, default=1.0)  # inference-time adapter strength (lambda)
    ap.add_argument("--outdir", default=str(C.HERE / "results" / "distill" / "lora"))
    args = ap.parse_args()
    tts, g51 = load(scale=args.scale, ref=args.ref)
    if args.batch:
        outdir = C.HERE / args.outdir; outdir.mkdir(parents=True, exist_ok=True)
        for l in open(args.batch, encoding="utf-8"):
            r = json.loads(l)
            w = gen(tts, g51, r["text"], r["register"])
            sf.write(outdir / f"{r['id']}.wav", w, C.SAMPLE_RATE)
            print(f"  {r['id']} [{r['register']}] {len(w)/16000:.1f}s", flush=True)
        print(f"done -> {outdir}")
    elif args.register == "auto":
        from gate import RegisterGate
        w, routes = synthesize_auto(tts, g51, args.text, RegisterGate())
        for reg, inten, path in routes:
            print(f"  {reg:<13} intensity={inten:.2f} -> {path}")
        sf.write(args.out, w, C.SAMPLE_RATE); print(f"saved {len(w)/16000:.1f}s -> {args.out}")
    else:
        w = gen(tts, g51, args.text, args.register)
        sf.write(args.out, w, C.SAMPLE_RATE); print(f"saved {len(w)/16000:.1f}s -> {args.out}")


if __name__ == "__main__":
    main()
