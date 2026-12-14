"""
SparkTTS inference — Bangla-English code-mixed TTS.

Usage:
    python inference.py "আপনার টেক্সট এখানে দিন।"
    python inference.py "আপনার টেক্সট।" --output my_audio.wav
    python inference.py "আপনার টেক্সট।" --ref_audio /path/to/custom_reference.wav
"""
import argparse
import sys
import os
from pathlib import Path

import numpy as np
import scipy.io.wavfile as wav

HERE = Path(__file__).parent.resolve()
sys.path.insert(0, str(HERE / "model" / "Spark-TTS"))
sys.path.insert(0, str(HERE / "model" / "assets"))

import torch
from cli.SparkTTS import SparkTTS
from tts_utils import generate_audio

MODEL_DIR = HERE / "model"
DEFAULT_REF = HERE.parent / "Empathy" / "references" / "speaker_16k.wav"   # 16 kHz mono speaker reference clip
SAMPLE_RATE = 16000


def main():
    parser = argparse.ArgumentParser(description="SparkTTS inference")
    parser.add_argument("text", help="Text to synthesise")
    parser.add_argument("--output", default="output.wav", help="Output .wav path")
    parser.add_argument("--ref_audio", default=str(DEFAULT_REF),
                        help="Reference audio for voice cloning")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--repetition_penalty", type=float, default=1.15)
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"Loading model from {MODEL_DIR} on {device} ...")
    tts = SparkTTS(MODEL_DIR, device=device)

    print(f"Synthesising ({len(args.text)} chars) ...")
    audio = generate_audio(
        tts,
        args.text,
        ref_wav=args.ref_audio,
        repetition_penalty=args.repetition_penalty,
        temperature=args.temperature,
    )

    audio_int16 = (audio * 32767).clip(-32768, 32767).astype(np.int16)
    wav.write(args.output, SAMPLE_RATE, audio_int16)
    duration = len(audio) / SAMPLE_RATE
    print(f"Saved {duration:.1f}s audio → {args.output}")


if __name__ == "__main__":
    main()
