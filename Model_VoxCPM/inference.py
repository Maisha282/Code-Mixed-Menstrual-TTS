"""
VoxCPM Menstrual-health Bangla TTS — inference script.

Usage:
    python inference.py "তোমার শরীর এখন recovery mode চাইতে পারে।"
    python inference.py "your text" --output /path/to/out.wav
    python inference.py "your text" --ref_wav /path/to/ref.wav --ref_text "transcript"
"""
import sys
import re
import json
import argparse
import numpy as np
import soundfile as sf
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(ROOT / "VoxCPM" / "src"))
sys.path.insert(0, str(ROOT))

from voxcpm.core import VoxCPM
from voxcpm.model.voxcpm import LoRAConfig
from utils import patch_prompt_cache

# ── defaults ─────────────────────────────────────────────────────────────────
# Speaker reference: a 16 kHz mono clip and its exact transcript.
REF_DIR          = ROOT.parent / "Empathy" / "references"
DEFAULT_REF_WAV  = str(REF_DIR / "speaker_16k.wav")
_REF_TXT         = REF_DIR / "speaker_16k.txt"
DEFAULT_REF_TEXT = _REF_TXT.read_text(encoding="utf-8").strip() if _REF_TXT.exists() else ""
OUTPUT_DIR         = ROOT / "outputs"
CFG_VALUE          = 2.0
INFERENCE_TIMESTEPS = 10
SILENCE_GAP_SEC    = 0.25

# ── sentence chunking ─────────────────────────────────────────────────────────
# Split on Bangla (।) and Western (.!?) sentence terminators.
# Keeps each chunk short so the autoregressive LM doesn't drift mid-sentence.
_SPLIT_RE = re.compile(r'(?<=[।.!?])\s+')

def split_sentences(text):
    parts = [p.strip() for p in _SPLIT_RE.split(text.strip()) if p.strip()]
    return parts if parts else [text.strip()]

# ── model loading ─────────────────────────────────────────────────────────────
def load_model():
    lora_dir = ROOT / "lora"
    with open(lora_dir / "lora_config.json") as f:
        info = json.load(f)
    lora_cfg = LoRAConfig(**info["lora_config"])

    model = VoxCPM.from_pretrained(
        hf_model_id=str(ROOT),
        lora_config=lora_cfg,
        lora_weights_path=str(lora_dir),
        load_denoiser=False,
        optimize=False,
    )
    patch_prompt_cache(model.tts_model)
    return model

# ── generation ────────────────────────────────────────────────────────────────
def generate(model, text, ref_wav=DEFAULT_REF_WAV, ref_text=DEFAULT_REF_TEXT):
    if not Path(ref_wav).exists() or not ref_text:
        raise FileNotFoundError(
            "VoxCPM needs a reference clip and its transcript: pass --ref_wav/--ref_text, or add "
            "Empathy/references/speaker_16k.wav and Empathy/references/speaker_16k.txt")
    sentences = split_sentences(text)
    sr = model.tts_model.sample_rate
    silence = np.zeros(int(SILENCE_GAP_SEC * sr), dtype=np.float32)

    chunks = []
    for i, sent in enumerate(sentences):
        print(f"  [{i+1}/{len(sentences)}] {sent[:70]}...", flush=True)
        audio = model.generate(
            text=sent,
            prompt_wav_path=ref_wav,
            prompt_text=ref_text,
            cfg_value=CFG_VALUE,
            inference_timesteps=INFERENCE_TIMESTEPS,
        )
        chunks.append(audio)
        if i < len(sentences) - 1:
            chunks.append(silence)

    return np.concatenate(chunks), sr

# ── CLI ───────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="VoxCPM Bangla TTS inference")
    parser.add_argument("text", help="Text to synthesize")
    parser.add_argument(
        "--output", default=None,
        help="Output WAV path (default: outputs/<timestamp>.wav)"
    )
    parser.add_argument(
        "--ref_wav", default=DEFAULT_REF_WAV,
        help="Reference voice WAV (must be 16kHz mono)"
    )
    parser.add_argument(
        "--ref_text", default=DEFAULT_REF_TEXT,
        help="Exact transcript of the reference WAV"
    )
    args = parser.parse_args()

    print("Loading model...", flush=True)
    model = load_model()
    print(f"Model ready. Generating {len(split_sentences(args.text))} sentence(s)...", flush=True)

    audio, sr = generate(model, args.text, args.ref_wav, args.ref_text)

    if args.output:
        out_path = Path(args.output)
    else:
        OUTPUT_DIR.mkdir(exist_ok=True)
        out_path = OUTPUT_DIR / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.wav"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), audio, sr)
    print(f"Saved: {out_path}  ({len(audio)/sr:.2f}s)", flush=True)


if __name__ == "__main__":
    main()
