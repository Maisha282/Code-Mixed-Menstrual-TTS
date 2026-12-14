"""
Step 5 (VoxCPM) — empathy self-distillation targets.
For each labeled sentence of a register r: render NEUTRAL audio with the frozen VoxCPM,
reshape with the rich prosody teacher T_r, save the empathetic wav, and write a
{audio, text} manifest that VoxCPM's own training pipeline consumes.
No empathetic recordings — the base model + PSOLA teacher supervise themselves.

    python build_vox_distill.py --register compassion --n 120
"""
import sys, json, argparse
from pathlib import Path
import numpy as np, soundfile as sf, librosa

ROOT = Path(__file__).parent.resolve()
MENO = ROOT.parent
sys.path.insert(0, str(MENO / "Empathy"))
import rich_psola as RP                    # our register-conditioned TD-PSOLA teacher
from inference import load_model, generate, DEFAULT_REF_WAV, DEFAULT_REF_TEXT

LABELS = MENO / "Empathy" / "labels.jsonl"
TEST = MENO / "Dataset" / "Test" / "Menstrual_Health_Test_1000.csv"
OUT = ROOT / "empathy_data"


def test1000():
    import pandas as pd
    df = pd.read_csv(TEST, encoding="utf-8-sig")
    return set(str(t).strip() for t in df["raw_text"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--register", default="compassion")
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--aug", type=int, default=1, help="neutral renders per sentence (stochastic augmentation)")
    args = ap.parse_args()
    reg = args.register
    f0m, durm, rngm = RP.RICH[reg] if reg in RP.RICH else (1.0, 1.0, 1.0)   # RICH = (F0, dur, range)
    name = reg
    wavdir = OUT / name; wavdir.mkdir(parents=True, exist_ok=True)

    banned = test1000()
    rows = [json.loads(l) for l in open(LABELS, encoding="utf-8")]
    picked, seen = [], set()
    for r in rows:
        if r["register"] != reg: continue
        t = str(r["text"]).strip()
        if t in banned or t in seen: continue
        seen.add(t); picked.append(r)
        if len(picked) >= args.n: break
    print(f"{reg}: {len(picked)} sentences (teacher T_r = F0×{f0m}, dur×{durm}, range×{rngm})")

    model = load_model()
    man_path = OUT / f"manifest_{name}.jsonl"
    man = open(man_path, "w", encoding="utf-8")
    done = 0
    for i, r in enumerate(picked):
        text = str(r["text"]).strip()
        for a in range(args.aug):                                        # stochastic augmentation
            try:
                audio, sr = generate(model, text, DEFAULT_REF_WAV, DEFAULT_REF_TEXT)  # neutral render
                if sr != 16000:
                    audio = librosa.resample(np.asarray(audio, float), orig_sr=sr, target_sr=16000); sr = 16000
                emp = RP.realize_rich(np.asarray(audio, np.float64), f0m, durm, rngm)   # register prosody
                sfx = "" if args.aug == 1 else f"_{a}"
                wp = wavdir / f"{r['id']}{sfx}.wav"; sf.write(wp, np.asarray(emp, np.float32), 16000)
                man.write(json.dumps({"audio": str(wp), "text": text, "register": reg}, ensure_ascii=False) + "\n")
                man.flush(); done += 1
            except Exception as e:
                print(f"  [{i+1}.{a}] FAIL: {e}", flush=True)
        if (i + 1) % 10 == 0: print(f"  {i+1}/{len(picked)}", flush=True)
    man.close()
    print(f"done: {done} empathetic targets -> {man_path}  | wavs -> {wavdir}")


if __name__ == "__main__":
    main()
