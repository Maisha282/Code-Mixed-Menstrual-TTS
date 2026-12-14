"""
Step 3 (inference wrapper) — the register gate used at inference.

gate(text) -> (register, intensity)
  - register + intensity from the winning frozen encoder (multilingual-e5-base) + LR/Ridge
    trained in train_gate.py (gate_model/gate.pkl).
  - register == "neutral" => intensity 0.0.
  - CLINICAL-TERM SAFETY: cap intensity at 0.5 for chunks containing a Latin token of
    >=3 letters (strong softening only on pure-Bangla emotional chunks; English medical
    terms are never delivered with heavy prosody manipulation).
"""
import re
import numpy as np
import config as C

GATE_PKL = C.HERE / "gate_model" / "gate.pkl"
_LATIN3 = re.compile(r"[A-Za-z]{3,}")


class RegisterGate:
    def __init__(self, latin_cap=0.5):
        import joblib
        from sentence_transformers import SentenceTransformer
        d = joblib.load(GATE_PKL)
        self.registers = d["registers"]
        self.clf, self.reg = d["clf"], d["reg"]
        self.enc = SentenceTransformer(d["encoder"])
        self.latin_cap = latin_cap

    def __call__(self, text):
        e = self.enc.encode([text], normalize_embeddings=True)
        register = self.registers[int(self.clf.predict(e)[0])]
        if register == "neutral":
            intensity = 0.0
        else:
            intensity = float(np.clip(self.reg.predict(e)[0], 0.0, 1.0))
            if _LATIN3.search(text):                       # clinical-term safety cap
                intensity = min(intensity, self.latin_cap)
        return register, round(intensity, 3)


if __name__ == "__main__":
    g = RegisterGate()
    for t in ["Heavy bleeding হলে ভয় পেয়ো না, তুমি একা নও।",
              "প্রতি ৬ ঘণ্টা পর একটা পিল নাও।",
              "তোমার কষ্ট valid এবং গুরুত্ব পাওয়ার মতো।",
              "Fibroid হলো জরায়ুর একটি benign টিউমার।",
              "নিজের যত্ন নাও, নিয়মিত হাঁটো।"]:
        print(g(t), "|", t[:50])
