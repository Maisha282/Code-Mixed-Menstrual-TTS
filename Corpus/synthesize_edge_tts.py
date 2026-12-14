"""
Synthetic speech generation for MHC (D_syn): y_syn = S_Edge(x~).

Each phonetically normalized sentence x~ (tts_text) is synthesized with Edge-TTS using the
female Bangla voice bn-BD-NabanitaNeural. Edge-TTS returns 24 kHz mono MP3; with --wav16k
the clips are validated, converted to mono and resampled to 16 kHz WAV, the format used to
train the TTS models (each waveform is paired with the ORIGINAL raw_text, not tts_text).

    python Corpus/synthesize_edge_tts.py --csv Dataset/Test/Menstrual_Health_Test_1000.csv \
        --out_dir outputs/edge_tts --wav16k
Resumable: existing files are skipped.
"""
import argparse
import asyncio
import csv
import os
import sys
from pathlib import Path

import edge_tts

sys.path.insert(0, str(Path(__file__).parent))
from phonetic_normalization import normalize_for_tts  # noqa: E402

VOICE = "bn-BD-NabanitaNeural"
MAX_CHARS = 4500
SR = 16000


async def generate_audio_safe(text, file_path, retries=5):
    """Synthesize one sentence to MP3 with retries (Edge-TTS is rate limited)."""
    if not text or not str(text).strip():
        print("Skipped empty text:", file_path)
        return False
    text = str(text)[:MAX_CHARS]
    for attempt in range(1, retries + 1):
        try:
            communicate = edge_tts.Communicate(text=text, voice=VOICE, rate="+0%", pitch="+0Hz")
            await communicate.save(str(file_path))
            await asyncio.sleep(0.15)          # avoid rate limiting
            return True
        except Exception as e:                 # network / service errors
            Path(file_path).unlink(missing_ok=True)   # never leave a partial file behind
            wait = attempt * 5
            print(f"[{attempt}/{retries}] {file_path.name}: {e} -> retry in {wait}s")
            await asyncio.sleep(wait)
    print("Failed after retries:", file_path)
    return False


def to_wav16k(mp3_path, wav_path):
    """Validate, down-mix to mono and resample to 16 kHz (soundfile reads MP3 via libsndfile>=1.1)."""
    import numpy as np
    import soundfile as sf
    import soxr
    audio, sr = sf.read(str(mp3_path), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != SR:
        audio = soxr.resample(audio, sr, SR)
    if audio.size == 0 or not np.isfinite(audio).all():
        raise ValueError(f"invalid audio: {mp3_path}")
    sf.write(str(wav_path), audio, SR, subtype="PCM_16")


async def main_async(args):
    rows = list(csv.DictReader(open(args.csv, encoding="utf-8-sig")))
    out = Path(args.out_dir); mp3_dir = out / "mp3"; mp3_dir.mkdir(parents=True, exist_ok=True)
    wav_dir = out / "wav16k"
    if args.wav16k:
        wav_dir.mkdir(parents=True, exist_ok=True)
    done = 0
    for r in rows:
        rid = str(int(r["id"]))
        text = r.get("tts_text") or normalize_for_tts(r["raw_text"])
        mp3 = mp3_dir / f"{rid}.mp3"
        if not (mp3.exists() and mp3.stat().st_size > 0):
            await generate_audio_safe(text, mp3)
        ok = mp3.exists() and mp3.stat().st_size > 0
        if args.wav16k and ok and not (wav_dir / f"{rid}.wav").exists():
            to_wav16k(mp3, wav_dir / f"{rid}.wav")
        done += 1
        if done % 50 == 0:
            print(f"{done}/{len(rows)}", flush=True)
    print(f"done: {done} sentences -> {out}")


def main():
    ap = argparse.ArgumentParser(description="Edge-TTS synthesis of normalized MHC text")
    ap.add_argument("--csv", required=True, help="CSV with id and raw_text (and optionally tts_text)")
    ap.add_argument("--out_dir", default="outputs/edge_tts")
    ap.add_argument("--wav16k", action="store_true", help="also write 16 kHz mono WAV")
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
