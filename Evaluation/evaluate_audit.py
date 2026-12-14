"""
TTS quality evaluation with Gemini-3.5-Flash as an LLM judge (via OpenRouter).

For every synthesized clip the judge receives the audio and its ground-truth text and
returns a strict code-mixed transcription, WER/CER, a sentence-level MOS proxy, language
switches, critical clinical mispronunciation, a word-by-word pronunciation audit and
engineering feedback (the prompt is reproduced in the Appendix).

Reads  : Dataset/Test/Menstrual_Health_Test_1000.csv   (ground truth = raw_text)
Audio  : <audio_dir>/<id>.wav                           (your synthesized clips)
Output : <out_dir>/<id>.json                            (one audit per clip)

Usage:
  export OPENROUTER_API_KEY="sk-or-..."
  python Evaluation/evaluate_audit.py --audio_dir outputs/spark_tts           # all ids (resumable)
  python Evaluation/evaluate_audit.py --audio_dir outputs/spark_tts 1 2 3     # selected ids
"""
import os
import sys
import json
import re
import time
import base64
import requests
from datetime import datetime
from pathlib import Path

import pandas as pd

# ── Config ────────────────────────────────────────────────────────────────────
MODEL       = os.environ.get("OPENROUTER_MODEL", "google/gemini-3.5-flash")
ENDPOINT    = "https://openrouter.ai/api/v1/chat/completions"
MAX_RETRIES = 5

# ── Paths (relative to the repository root) ──────────────────────────────────
HERE      = Path(__file__).parent.resolve()          # <repo>/Evaluation
REPO      = HERE.parent                              # <repo>

CSV_PATH  = REPO / "Dataset" / "Test" / "Menstrual_Health_Test_1000.csv"
AUDIO_DIR = REPO / "outputs" / "generated_audio"     # overridden by --audio_dir
OUT_DIR   = AUDIO_DIR / "audit_jsons"                # overridden by --out_dir

# ─────────────────────────────────────────────────────────────────────────────

PROMPT_TEMPLATE = """You are an expert speech-language pathologist, phonetician, and QA automation auditor specializing in South Asian code-mixed conversational AI systems.

TASK:
Analyze the attached audio clip. This clip contains code-mixed speech (Bangla + English). You must perform a dual-pass processing step:
1. Strict Code-Mixed Transcription: Transcribe the audio ensuring that English medical/technical terms are written in standard English Latin script tokens, and native Bangla words are written in native Bengali script. Do not phonetically flatten English words into Bengali script (e.g., write "Pregnancy", NOT "প্রেগন্যান্সি").
2. Granular Quality Audit: Evaluate the phonetics, naturalness, and safety of the synthetic speech.
3. Provide the WER and CER based on the transcription and the ground truth.

I am providing the audio clip and its intended target text:
AUDIO_CLIP: (attached)
GROUND_TRUTH_TEXT: __GROUND_TRUTH__
Output the results exactly in the following JSON format. Do not include any conversational intro or outro prose outside the JSON block.

{
  "transcription": {
    "normalized_code_mixed_text": "[Insert the strict code-mixed transcription here]"
  },
  "overall_metrics": {
    "sentence_level_mos_proxy": [Float between 1.0 and 5.0],
    "language_switches_detected": [Integer count],
    "critical_clinical_mispronunciation": "[YES/NO]"
  },
  "tokenized_word_by_word_breakdown": [
    {
      "word": "[Word as distinctly heard in the audio]",
      "intended_word": "[Corrected target word based on context]",
      "script": "[BN or EN]",
      "pronunciation_quality": [Integer 1 to 5],
      "boundary_artifact": "[YES/NO]",
      "linguistic_commentary": "[Notes on accent, robotic cadence, vowel lengthening, or boundary glitching]"
    }
  ],
  "engineering_and_deployment_feedback": {
    "core_architectural_failures": "[Summarize any phonetic transition issues, missing pauses, or robotic cadence]",
    "actionable_fixes": "[Concrete recommendations for model adjustments, punctuation manipulation, or phonetic spelling fixes]"
  }
"Metrics: "{
"WER": "[]"
"CER": "[]"
"Comments": "[what was missing in the transcription compare to the ground truth]"
}"""


def get_key():
    k = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENROUTER_KEY")
    if not k:
        raise SystemExit('No key. Run: export OPENROUTER_API_KEY="sk-or-..."')
    return k


def _first_balanced_object(text):
    """Return (parsed_dict, end_index) for the first complete {...} block, or (None, -1)."""
    start = text.find("{")
    if start == -1:
        return None, -1
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1]), i + 1
                    except Exception:
                        return None, i + 1
    return None, -1


def _extract_json(text):
    """Parse the model output: the main audit object plus the trailing (malformed)
    Metrics block. Handles the prompt's curly-quote / comma-less Metrics tail."""
    if not text:
        return None
    try:
        return json.loads(text)
    except Exception:
        pass
    main, end = _first_balanced_object(text)
    if main is None:
        a, b = text.find("{"), text.rfind("}")
        if a != -1 and b != -1:
            try:
                return json.loads(text[a:b + 1])
            except Exception:
                return None
        return None
    tail = text[end:]
    norm = tail.replace("“", '"').replace("”", '"')
    metrics = {}
    for fld in ("WER", "CER", "Comments"):
        m = re.search(rf'"{fld}"\s*:\s*"(.*?)"', norm, re.DOTALL)
        if m:
            metrics[fld] = m.group(1).strip()
    if metrics and "Metrics" not in main:
        main["Metrics"] = metrics
    return main


def audit_one(session, key, rid, ground_truth):
    wav = AUDIO_DIR / f"{rid}.wav"
    b64 = base64.b64encode(wav.read_bytes()).decode("ascii")
    prompt = PROMPT_TEMPLATE.replace("__GROUND_TRUTH__", ground_truth)
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}},
        ]}],
        "usage": {"include": True},
    }
    headers = {"Authorization": f"Bearer {key}", "X-Title": "MenoTTS Audit"}
    for attempt in range(1, MAX_RETRIES + 1):
        r = session.post(ENDPOINT, headers=headers, json=payload, timeout=240)
        if r.status_code == 200:
            d = r.json()
            content = d["choices"][0]["message"]["content"]
            cost = (d.get("usage") or {}).get("cost", 0.0) or 0.0
            return content, float(cost)
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(min(attempt * 5, 60))
            continue
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
    raise RuntimeError("exhausted retries")


def main(ids):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(CSV_PATH)
    gt_lookup = {int(r["id"]): str(r["raw_text"]) for _, r in df.iterrows()}
    if not ids:
        ids = [int(r["id"]) for _, r in df.iterrows()]

    key = get_key()
    session = requests.Session()
    spend = 0.0

    for rid in ids:
        out_path = OUT_DIR / f"{rid:05d}.json"
        if out_path.exists():
            print(f"[id {rid:05d}] already audited → skip", flush=True)
            continue
        gt = gt_lookup.get(rid, "")
        try:
            content, cost = audit_one(session, key, rid, gt)
            spend += cost
            parsed = _extract_json(content)
            gen_text = ""
            if parsed:
                gen_text = (parsed.get("transcription") or {}).get("normalized_code_mixed_text", "")
            record = {
                "id": f"{rid:05d}",
                "ground_truth_text": gt,
                "generated_text": gen_text,
                "gemini_output": parsed if parsed is not None else {"_raw": content},
                "model": MODEL,
                "cost_usd": round(cost, 5),
                "timestamp": datetime.now().isoformat(timespec="seconds"),
            }
            out_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"[id {rid:05d}] saved {out_path.name}  (cost ${cost:.4f}, "
                  f"running ${spend:.3f})", flush=True)
        except Exception as e:
            print(f"[id {rid:05d}] FAILED: {e}", flush=True)

    print(f"\nDone. Spent ${spend:.4f}. JSONs → {OUT_DIR}", flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Gemini LLM-as-judge TTS quality audit")
    ap.add_argument("ids", nargs="*", type=int, help="test ids to audit (default: all)")
    ap.add_argument("--audio_dir", default=str(AUDIO_DIR), help="folder with <id>.wav clips")
    ap.add_argument("--out_dir", default=None, help="where to write JSONs (default: <audio_dir>/audit_jsons)")
    ap.add_argument("--csv", default=str(CSV_PATH), help="test-set CSV with id and raw_text")
    a = ap.parse_args()
    AUDIO_DIR = Path(a.audio_dir).resolve()
    OUT_DIR = Path(a.out_dir).resolve() if a.out_dir else AUDIO_DIR / "audit_jsons"
    CSV_PATH = Path(a.csv).resolve()
    main(a.ids)
