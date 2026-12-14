"""Chunking utilities for SparkTTS Bangla-English TTS inference."""
import re
import numpy as np


def split_sentences(text: str) -> list[str]:
    """Split on Bangla/Latin sentence boundaries (।.!?)."""
    parts = re.split(r'(?<=[।.!?])\s+', str(text).strip())
    return [p.strip() for p in parts if p.strip()]


def tokens_for_chunk(chunk: str) -> int:
    """Estimate max_new_tokens for a chunk. Floor 220 for short sentences."""
    return max(220, len(chunk.split()) * 35)


def generate_audio(
    tts,
    text: str,
    ref_wav: str,
    repetition_penalty: float = 1.15,
    temperature: float = 0.8,
) -> np.ndarray:
    """
    Synthesise text in sentence chunks, join with 0.1 s silence.

    Returns float32 numpy array at 16 kHz.
    """
    chunks = split_sentences(text)
    wavs = []
    for chunk in chunks:
        max_tok = tokens_for_chunk(chunk)
        w = tts.inference(
            text=chunk,
            prompt_speech_path=ref_wav,
            prompt_text=None,
            max_new_tokens=max_tok,
            repetition_penalty=repetition_penalty,
            temperature=temperature,
        )
        arr = np.asarray(w)
        if arr.size > 0:
            wavs.append(arr)

    if not wavs:
        return np.zeros(16000, dtype=np.float32)

    silence = np.zeros(1600, dtype=wavs[0].dtype)  # 0.1 s at 16 kHz
    out = wavs[0]
    for w in wavs[1:]:
        out = np.concatenate([out, silence, w])
    return out
