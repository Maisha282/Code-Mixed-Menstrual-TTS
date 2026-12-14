"""
Step 5 — manufacture self-distillation targets (NO empathy recordings needed).

For each TRAIN-split labeled sentence (register from labels.jsonl, disjoint from the
1000 test set):
  1. render NEUTRAL audio with frozen Spark-TTS from the cloned speaker (ref_51)
  2. PSOLA-soften to the validated empathetic prosody for that register (teacher)
  3. re-encode the softened audio through BiCodec -> empathetic SEMANTIC tokens (target)
Speaker is carried by ref_51's GLOBAL tokens (fixed); prosody by the SEMANTIC tokens.
Neutral-register rows keep the neutral semantics (identity) so the adapter learns to
leave neutral speech unchanged.

Output: results/distill/data.jsonl  {text, register, intensity, global_ids[], target_semantic[]}
        results/distill/verify/*.wav  (detok of a few targets to confirm they sound empathetic)

    python build_distill_data.py --per_reg 300 --registers compassion,reassurance,alert,encouragement,neutral
"""
import sys, json, argparse, tempfile, os, hashlib
from pathlib import Path
import numpy as np, soundfile as sf, torch
import config as C
import rich_psola as RP

SPARK = C.SPARK_DIR
sys.path.insert(0, str(SPARK / "Spark-TTS")); sys.path.insert(0, str(SPARK / "assets"))
REF = str(C.HERE / "references" / "speaker_16k.wav")   # fixed speaker clip g* (16 kHz, user supplied)
OUT = C.HERE / "results" / "distill"
NCACHE = OUT / "neutral_cache"          # cache neutral renders so target tweaks skip re-render
LABELS = C.HERE / "labels.jsonl"

# FINAL register-appropriate prosody teacher (F0 mult, dur mult, F0-RANGE mult).
# warm = deep/slow/slightly-narrowed; encouragement = bright/lively/WIDE; alert = raised/crisp/FLAT.
RICH_FINAL = {"compassion": (0.87, 1.09, 0.80), "reassurance": (0.89, 1.07, 0.85),
              "alert": (1.05, 0.95, 0.50), "encouragement": (1.06, 0.96, 1.45),
              "neutral": (1.00, 1.00, 1.00)}


def test1000_texts():
    import pandas as pd
    df = pd.read_csv(C.REPO / "Dataset" / "Test" / "Menstrual_Health_Test_1000.csv", encoding="utf-8-sig")
    return set(str(t).strip() for t in df["raw_text"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_reg", type=int, default=300)
    ap.add_argument("--registers", default="compassion,reassurance,alert,encouragement,neutral")
    ap.add_argument("--labels", default=str(LABELS), help="jsonl with {text,register,intensity}")
    ap.add_argument("--seed", type=int, default=3)
    args = ap.parse_args()
    regs = args.registers.split(",")
    torch.manual_seed(args.seed)
    (OUT / "verify").mkdir(parents=True, exist_ok=True)

    from cli.SparkTTS import SparkTTS
    tts = SparkTTS(SPARK, device=torch.device("cuda"))
    tok = tts.tokenizer

    # fixed speaker global tokens from ref_51
    g51, _ = tts.audio_tokenizer.tokenize(REF)
    global_ids = [int(i) for i in g51.squeeze().tolist()]
    print(f"speaker global tokens (ref_51): {len(global_ids)} ids")

    banned = test1000_texts()
    rows = [json.loads(l) for l in open(args.labels, encoding="utf-8")]
    picked, seen = [], set()
    for reg in regs:
        c = 0
        for r in rows:
            if r["register"] != reg: continue
            t = str(r["text"]).strip()
            if t in banned or t in seen: continue
            seen.add(t); picked.append(r); c += 1
            if c >= args.per_reg: break
        print(f"  {reg}: {c} sentences")

    done = set()
    dpath = OUT / "data.jsonl"
    if dpath.exists():
        for l in open(dpath, encoding="utf-8"): done.add(json.loads(l)["text"])
    fout = open(dpath, "a", encoding="utf-8")
    NCACHE.mkdir(parents=True, exist_ok=True)
    nv = 0
    for i, r in enumerate(picked):
        text, reg, inten = str(r["text"]).strip(), r["register"], float(r.get("intensity", 0.7))
        if text in done: continue
        try:
            # neutral render: reuse cache if present (so target changes don't re-render)
            ncpath = NCACHE / (hashlib.sha1(text.encode("utf-8")).hexdigest()[:16] + ".wav")
            if ncpath.exists():
                y = np.asarray(sf.read(ncpath)[0], np.float32)
            else:
                wav = tts.inference(text, prompt_speech_path=REF, temperature=0.8, top_k=50, top_p=0.95)
                y = np.asarray(wav.squeeze().cpu().numpy() if torch.is_tensor(wav) else wav, np.float32)
                sf.write(ncpath, y, 16000)
            f0m, durm, rngm = RICH_FINAL[reg]
            yp = y if reg == "neutral" else RP.realize_rich(np.asarray(y, np.float64), f0m, durm, rngm)
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                sf.write(tf.name, yp, 16000); tmp = tf.name
            _, sem = tts.audio_tokenizer.tokenize(tmp); os.unlink(tmp)
            target = [int(s) for s in sem.squeeze().tolist()]
            fout.write(json.dumps({"text": text, "register": reg, "intensity": inten,
                                   "global_ids": global_ids, "target_semantic": target}, ensure_ascii=False) + "\n")
            fout.flush()
            if nv < 6:  # verify: detok target back to audio (should sound empathetic, speaker=51)
                w = tts.audio_tokenizer.detokenize(g51.squeeze(0),
                        torch.tensor(target).long().unsqueeze(0).to(tts.device))
                sf.write(OUT / "verify" / f"{reg}_{i}.wav", w, 16000); nv += 1
            print(f"  [{i+1}/{len(picked)}] {reg} len_sem={len(target)}  {text[:40]}", flush=True)
        except Exception as e:
            print(f"  [{i+1}] FAILED {reg}: {e}", flush=True)
    fout.close()
    n = sum(1 for _ in open(dpath, encoding="utf-8"))
    print(f"\ndone -> {dpath}  ({n} examples) | verify wavs -> {OUT/'verify'}")


if __name__ == "__main__":
    main()
