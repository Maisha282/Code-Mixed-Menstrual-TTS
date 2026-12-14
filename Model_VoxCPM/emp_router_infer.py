"""
Step 7 (VoxCPM) — empathetic inference with the register gate and router.

Mirrors the Spark-TTS empathy pipeline exactly:
  gate g_φ(x) -> (register, intensity)      [reused Empathy/gate.py, frozen E5 + LR/Ridge]
  router:
    neutral, alert   -> BYPASS (frozen domain base; a warning is best delivered plainly)
    compassion       -> compassion adapter   (Model_VoxCPM_empathy/compassion_lora.pt)
    reassurance      -> reassurance adapter
    encouragement    -> encouragement adapter
  each warm register applies its adapter at a register-specific strength λ_r.

The domain LoRA is baked into the base once; per sentence we swap the selected
register adapter into the LoRA slots and set λ_r. Base model on disk is untouched.

    python emp_router_infer.py "তোমার কষ্ট valid। প্রতি ৬ ঘণ্টা পর পিল নাও। সব ঠিক হয়ে যাবে।"
    python emp_router_infer.py            # runs a built-in multi-register demo
"""
import sys, math, argparse
from pathlib import Path
import numpy as np, soundfile as sf, torch

ROOT = Path(__file__).parent.resolve()
MENO = ROOT.parent
sys.path.insert(0, str(ROOT / "VoxCPM" / "src"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(MENO / "Empathy"))

from voxcpm.modules.layers.lora import LoRALinear
from inference import load_model, generate, split_sentences, DEFAULT_REF_WAV, DEFAULT_REF_TEXT
from gate import RegisterGate
import rich_psola as RP
import pyworld as pw

NBEST = 14  # candidates per warm-register sentence; VoxCPM's flow-matching variance means a
            # clean+warm render is rare (~1-3 in 10), so we draw many and select on empathy+naturalness

EMP_DIR = MENO / "Model_VoxCPM_empathy"
OUT = ROOT / "outputs" / "empathy_router"
BYPASS = {"neutral", "alert"}                       # routed to frozen base (matches Spark)
LAMBDA = {"compassion": 0.4, "reassurance": 0.4, "encouragement": 0.4}   # per-register strength
SILENCE = 0.25


def merge_domain(tts):
    """Bake the active domain LoRA into base weights; leave adapters reset (λ handled per sentence)."""
    n = 0
    for m in tts.modules():
        if isinstance(m, LoRALinear) and getattr(m, "r", 0) > 0 and m.lora_A is not None:
            with torch.no_grad():
                m.weight.data += ((m.lora_B @ m.lora_A) * float(m.scaling)).to(m.weight.dtype)
                torch.nn.init.kaiming_uniform_(m.lora_A, a=math.sqrt(5)); m.lora_B.zero_()
                m.scaling.fill_(0.0)                 # start bypassed
            n += 1
    return n


def load_adapters():
    """Load the register adapters trained by train_vox_empathy.py (<register>_lora.pt)."""
    reg = {}
    for r in ["compassion", "reassurance", "encouragement"]:
        p = EMP_DIR / f"{r}_lora.pt"
        if p.exists():
            reg[r] = torch.load(p, map_location="cpu")
    return reg


def apply_adapter(tts, params, sd, scale):
    """Copy a register adapter into the LoRA slots and set its strength λ."""
    if sd is None:                                   # bypass
        for m in tts.modules():
            if isinstance(m, LoRALinear) and getattr(m, "r", 0) > 0 and m.lora_A is not None:
                m.scaling.fill_(0.0)
        return
    for k, v in sd.items():
        if k in params:
            params[k].data.copy_(v.to(params[k].device, params[k].dtype))
    for m in tts.modules():
        if isinstance(m, LoRALinear) and getattr(m, "r", 0) > 0 and m.lora_A is not None:
            m.scaling.fill_(m._base_scaling * scale)


def gen_guarded(model, sent, want_full=True, ref_len=None):
    """Generate a sentence; if empathetic (slower) render early-stops, retry up to 5x."""
    best = None
    for _ in range(5 if want_full else 1):
        audio, sr = generate(model, sent, DEFAULT_REF_WAV, DEFAULT_REF_TEXT)
        if best is None or len(audio) > len(best): best = audio
        if not want_full or ref_len is None or len(audio) >= 0.9 * ref_len:
            return audio, sr
    return best, sr


def _flatness(y):
    import librosa
    S = np.abs(librosa.stft(np.asarray(y, np.float32))) + 1e-9
    return float(librosa.feature.spectral_flatness(S=S).mean())


def _pitch_stats(y, sr=16000):
    """Median F0 and F0 range (p90 - p10) from Praat; zeros for clips Praat cannot track."""
    import parselmouth
    try:
        snd = parselmouth.Sound(np.asarray(y, np.float64), sampling_frequency=sr)
        f0 = snd.to_pitch(pitch_floor=75, pitch_ceiling=400).selected_array["frequency"]
        f0 = f0[f0 > 0]
        if not f0.size:
            return 0.0, 0.0
        return float(np.median(f0)), float(np.percentile(f0, 90) - np.percentile(f0, 10))
    except Exception:
        return 0.0, 0.0


def _prosody(y):
    y = np.asarray(y, np.float32); med_f0, f0_range = _pitch_stats(y)
    f, _ = pw.harvest(np.ascontiguousarray(y, np.float64), 16000); v = f[f > 0]
    return med_f0, f0_range, (v.size / len(f) if len(f) else 0.0)


def gen_selected(model, sent, register, neu, n=NBEST):
    """Naturalness-aware best-of-N (Spark's scorer balanced empathy AND naturalness; the naive
    'closest-to-target' rule instead picks the most extreme, artifacted clip). Render N
    candidates, keep full-length ones, then pick the one that is BOTH close to register r's
    prosody target AND clean/voiced — so the selected clip reads as warm, not distorted."""
    f0m, durm, rngm = RP.RICH.get(register, (1.0, 1.0, 1.0))
    nf, nr, _ = _prosody(neu); nflat = _flatness(neu)
    cands = []
    for _ in range(n):
        y, sr = generate(model, sent, DEFAULT_REF_WAV, DEFAULT_REF_TEXT)
        if len(y) >= 0.85 * len(neu):
            cands.append(np.asarray(y, np.float32))
    if not cands:
        return gen_guarded(model, sent, want_full=True, ref_len=len(neu))[0]

    def score(y):
        mf, rg, vo = _prosody(y)
        if mf <= 0:
            return 1e9
        empathy = abs(np.log((mf + 1e-6) / (nf * f0m))) + 0.5 * abs(np.log((rg + 1e-6) / (nr * rngm)))
        naturalness = max(0.0, 0.62 - vo) * 4.0 + max(0.0, _flatness(y) - nflat) * 6.0   # penalize breathy / noisier-than-neutral
        return empathy + naturalness
    return min(cands, key=score)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="?", default=None)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    demo = ("তোমার এই কষ্টটা valid এবং গুরুত্ব পাওয়ার মতো। "        # compassion
            "প্রতি ৬ ঘণ্টা পর পিল নাও, ঠিকঠাক dose মেনে চলো। "        # neutral/alert -> bypass
            "চিন্তা কোরো না, সব ঠিক হয়ে যাবে, তুমি একা নও। "          # reassurance
            "নিজের যত্ন নাও, নিয়মিত হাঁটো, তুমি পারবে! ")             # encouragement
    text = args.text or demo

    print("loading gate + VoxCPM ...")
    gate = RegisterGate()
    model = load_model()
    tts = model.tts_model
    nmerged = merge_domain(tts)
    params = dict(tts.named_parameters())
    adapters = load_adapters()
    print(f"merged {nmerged} domain adapters; register adapters available: {sorted(adapters)}")

    sr = model.tts_model.sample_rate
    gap = np.zeros(int(SILENCE * sr), np.float32)
    pieces = []
    for i, sent in enumerate(split_sentences(text), 1):
        register, intensity = gate(sent)
        if register in BYPASS or register not in adapters:
            apply_adapter(tts, params, None, 0.0)
            audio, sr = gen_guarded(model, sent, want_full=False)
            route = f"BYPASS ({register})"
        else:
            lam = LAMBDA.get(register, 0.4)
            # neutral render = reference for the length guard AND the prosody-target baseline
            apply_adapter(tts, params, None, 0.0)
            ref, sr = gen_guarded(model, sent, want_full=False); ref = np.asarray(ref, np.float32)
            apply_adapter(tts, params, adapters[register], lam)
            audio = gen_selected(model, sent, register, ref, n=NBEST)   # best-of-N selection
            route = f"{register} adapter (λ={lam}, best-of-{NBEST}, ι={intensity})"
        sf.write(OUT / f"{i:02d}_{register}.wav", audio, sr)
        print(f"  [{i}] {route:38} {len(audio)/sr:5.2f}s | {sent[:46]}")
        pieces.append(audio); pieces.append(gap)

    full = np.concatenate(pieces)
    sf.write(OUT / "full_routed.wav", full, sr)
    print(f"\nrouted utterance -> {OUT/'full_routed.wav'} ({len(full)/sr:.2f}s)")


if __name__ == "__main__":
    main()
