"""
Step 3 - register gate g_phi.

Frozen multilingual-E5-base sentence embeddings + class-balanced logistic regression
(register) and ridge regression (intensity). The split holds out whole sentence frames
(near-duplicate clusters), so the reported macro-F1 is measured on unseen templates.

Output: gate_model/gate.pkl, loaded by gate.RegisterGate at inference.

    python train_gate.py
"""
import json
import numpy as np
import config as C
from label_registers import signature

LABELS = C.HERE / "labels.jsonl"
REGISTERS = ["compassion", "reassurance", "alert", "encouragement", "neutral"]
ENCODER = "intfloat/multilingual-e5-base"


def load():
    rows = [json.loads(l) for l in open(LABELS, encoding="utf-8")]
    rows = [r for r in rows if r.get("register") in REGISTERS]
    texts = [r["text"] for r in rows]
    y = np.array([REGISTERS.index(r["register"]) for r in rows])
    inten = np.array([float(r["intensity"]) if r["intensity"] is not None else 0.0 for r in rows])
    groups = np.array([signature(t) for t in texts])
    return texts, y, inten, groups


def main():
    import joblib
    from sentence_transformers import SentenceTransformer
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import f1_score
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    texts, y, inten, groups = load()
    tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=42).split(groups, groups=groups))
    assert not (set(groups[tr]) & set(groups[te])), "template leak"
    print(f"n={len(texts)} | train {len(tr)} / test {len(te)}")

    X = SentenceTransformer(ENCODER).encode(texts, batch_size=64, show_progress_bar=False,
                                            normalize_embeddings=True)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced"))
    clf.fit(X[tr], y[tr])
    reg = Ridge(alpha=1.0).fit(X[tr], inten[tr])

    pred = clf.predict(X[te])
    mf1 = f1_score(y[te], pred, average="macro", labels=range(len(REGISTERS)), zero_division=0)
    per = f1_score(y[te], pred, average=None, labels=range(len(REGISTERS)), zero_division=0)
    print(f"held-out-template macro-F1 {mf1:.3f} | " +
          " ".join(f"{r}={f:.2f}" for r, f in zip(REGISTERS, per)))

    (C.HERE / "gate_model").mkdir(exist_ok=True)
    joblib.dump({"encoder": ENCODER, "clf": clf, "reg": reg, "registers": REGISTERS},
                C.HERE / "gate_model" / "gate.pkl")
    print("saved gate_model/gate.pkl")


if __name__ == "__main__":
    main()
