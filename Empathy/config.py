"""
Shared configuration for the representation-level empathy pipeline.

The empathy adapter is learned by self-distillation: a register-conditioned TD-PSOLA
teacher turns neutral renders of the frozen domain TTS into empathetic targets, which
are re-encoded into the TTS representation and used to train a small LoRA adapter.
The base TTS weights never change.

All paths are relative to the repository root (see README.md for where to place the
model checkpoints).
"""
from pathlib import Path

# ── repo anchors ──────────────────────────────────────────────────────────────
HERE       = Path(__file__).parent.resolve()          # <repo>/Empathy
REPO       = HERE.parent                               # <repo>
SPARK_DIR  = REPO / "Model_Sparktts" / "model"         # LLM + BiCodec + config.yaml
SPARK_LIB  = SPARK_DIR / "Spark-TTS"                   # cloned Spark-TTS library
SPARK_LLM  = SPARK_DIR / "LLM"                         # domain-adapted Qwen2 checkpoint
TRAIN_META = REPO / "Dataset" / "Train" / "metadata.jsonl"
TRAIN_ROOT = REPO / "Dataset" / "Train"

SAMPLE_RATE = 16000


def is_code_mixed(text: str) -> bool:
    """A sentence is 'code-mixed' if it contains any Latin-script (English) token."""
    import re
    return bool(re.search(r"[A-Za-z]", str(text)))
