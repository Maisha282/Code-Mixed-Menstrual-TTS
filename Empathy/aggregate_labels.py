"""
Step 2 — Label aggregation & annotator QC.

Reads labels_full.csv (per-annotator register+intensity from Claude-4.5 / GPT-4o-mini /
Gemini-3.5). Produces the consensus training labels + a full agreement report:
  - majority vote (2-of-3) register; median intensity; neutral => intensity 0.0
  - Fleiss' kappa (register), ICC(2,1) (intensity), pairwise Cohen's kappa
  - GPT-outlier sensitivity: re-aggregate Claude+Gemini only, compare
  - per-annotator-vs-majority confusion, per-class counts
Outputs: labels.jsonl, disagreements.csv, agreement_report.md, human_check.csv

    python aggregate_labels.py
"""
import csv, json, collections, random
import numpy as np
import config as C

REGISTERS = ["compassion", "reassurance", "alert", "encouragement", "neutral"]
ANN = ["claude", "gpt", "gemini"]
CSV = C.HERE / "labels_full.csv"


def load():
    return list(csv.DictReader(open(CSV, encoding="utf-8")))


def cohen_kappa(a, b):
    pairs = [(x, y) for x, y in zip(a, b) if x in REGISTERS and y in REGISTERS]
    n = len(pairs)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in pairs) / n
    ca = collections.Counter(x for x, _ in pairs); cb = collections.Counter(y for _, y in pairs)
    pe = sum((ca[r] / n) * (cb[r] / n) for r in REGISTERS)
    return (po - pe) / (1 - pe + 1e-12)


def fleiss_kappa(triples):
    rows = [t for t in triples if all(x in REGISTERS for x in t) and len(t) == 3]
    if not rows:
        return float("nan")
    N, k, R = len(rows), len(REGISTERS), 3
    M = np.zeros((N, k), int)
    for i, t in enumerate(rows):
        for lab in t:
            M[i, REGISTERS.index(lab)] += 1
    P_i = ((M ** 2).sum(1) - R) / (R * (R - 1))
    p_j = M.sum(0) / (N * R)
    return float((P_i.mean() - (p_j ** 2).sum()) / (1 - (p_j ** 2).sum() + 1e-12))


def icc_2_1(M):
    """ICC(2,1): two-way random, single rater, absolute agreement. M = n subjects x k raters."""
    n, k = M.shape
    grand = M.mean()
    MSR = k * ((M.mean(1) - grand) ** 2).sum() / (n - 1)
    MSC = n * ((M.mean(0) - grand) ** 2).sum() / (k - 1)
    MSE = ((M - M.mean(1, keepdims=True) - M.mean(0, keepdims=True) + grand) ** 2).sum() / ((n - 1) * (k - 1))
    return float((MSR - MSE) / (MSR + (k - 1) * MSE + k * (MSC - MSE) / n + 1e-12))


def majority(regs, need):
    v = collections.Counter([r for r in regs if r in REGISTERS]).most_common(1)
    return v[0][0] if v and v[0][1] >= need else None


def main():
    rows = load()
    triples = [[r[f"{a}_register"] for a in ANN] for r in rows]

    # ── agreement stats ──
    fk = fleiss_kappa(triples)
    pk = {f"{a}-{b}": cohen_kappa([r[f"{a}_register"] for r in rows], [r[f"{b}_register"] for r in rows])
          for a, b in [("claude", "gpt"), ("claude", "gemini"), ("gpt", "gemini")]}
    Iraw = [[r[f"{a}_intensity"] for a in ANN] for r in rows]
    Imat = np.array([[float(x) for x in row] for row in Iraw
                     if all(x not in (None, "") for x in row)], float)
    icc = icc_2_1(Imat) if len(Imat) > 2 else float("nan")

    # ── primary aggregation: 3-way majority (2-of-3) ──
    records, dis = [], []
    for r, t in zip(rows, triples):
        reg = majority(t, 2)
        ints = [float(r[f"{a}_intensity"]) for a in ANN if r[f"{a}_intensity"] not in (None, "")]
        inten = 0.0 if reg == "neutral" else (float(np.median(ints)) if ints else None)
        rec = {"id": r["id"], "text": r["text"], "register": reg, "intensity": inten, "votes": t}
        records.append(rec)
        if reg is None:
            dis.append(r)
    counts = collections.Counter(x["register"] for x in records if x["register"])

    # ── GPT-outlier sensitivity: Claude+Gemini only (tie -> drop) ──
    cg = [majority([r["claude_register"], r["gemini_register"]], 2) for r in rows]  # both must agree
    cg_counts = collections.Counter(x for x in cg if x)
    changed = sum(1 for rec, c in zip(records, cg) if rec["register"] != c and c is not None)
    cg_labeled = sum(1 for x in cg if x)

    # ── per-annotator vs 3-way majority confusion (which annotator drifts where) ──
    ann_vs_maj = {a: collections.Counter() for a in ANN}
    for r, rec in zip(rows, records):
        if rec["register"]:
            for a in ANN:
                if r[f"{a}_register"] in REGISTERS:
                    ann_vs_maj[a][(rec["register"], r[f"{a}_register"])] += 1

    # ── outputs ──
    with open(C.HERE / "labels.jsonl", "w", encoding="utf-8") as f:
        for x in records:
            if x["register"]:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
    with open(C.HERE / "disagreements.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["id", "text"] + ANN)
        for r in dis:
            w.writerow([r["id"], r["text"]] + [r[f"{a}_register"] for a in ANN])

    # human anchor: 50 random labeled sentences for the author to hand-label
    random.seed(7)
    hc = random.sample([x for x in records if x["register"]], min(50, len(records)))
    with open(C.HERE / "human_check.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["id", "text", "author_register", "author_intensity", "ensemble_register"])
        for x in hc:
            w.writerow([x["id"], x["text"], "", "", x["register"]])

    # report
    lines = ["# Agreement report — register annotation (Claude-4.5 / GPT-4o-mini / Gemini-3.5)\n",
             f"- sentences: {len(rows)}  |  labeled (2-of-3 majority): {sum(1 for x in records if x['register'])}  "
             f"|  no-majority (dropped): {len(dis)} ({100*len(dis)/len(rows):.1f}%)\n",
             f"- **Fleiss' κ (register, 3 raters): {fk:.3f}**  ({'substantial' if fk>=0.6 else 'moderate'})\n",
             f"- **ICC(2,1) (intensity, 3 raters): {icc:.3f}**  (n={len(Imat)})\n",
             "- pairwise Cohen's κ (register):",
             *[f"    - {k}: {v:.3f}" for k, v in pk.items()],
             "\n## GPT-4o-mini outlier check",
             f"- claude–gemini κ = {pk['claude-gemini']:.3f} vs gpt pairs "
             f"({pk['claude-gpt']:.3f}, {pk['gpt-gemini']:.3f}) → "
             f"{'GPT is the weaker/outlier annotator.' if pk['claude-gemini']>max(pk['claude-gpt'],pk['gpt-gemini']) else 'no clear outlier.'}",
             f"- sensitivity: Claude+Gemini-only (both-agree) labels {cg_labeled} sentences; "
             f"{changed} of the 3-way labels differ from it ({100*changed/max(len(records),1):.1f}%).",
             f"- recommendation: {'3-way majority is stable (few changes) → keep it.' if changed/max(len(records),1) < 0.1 else 'material shift → report both aggregations.'}",
             "\n## Per-register counts (3-way majority)"]
    for reg in REGISTERS:
        flag = "  ⚠️ <150 (corpus ceiling — handle via class weighting)" if counts[reg] < 150 else ""
        lines.append(f"- {reg}: {counts[reg]}{flag}")
    lines.append("\n## Annotator drift vs majority (off-diagonal = disagreements)")
    for a in ANN:
        off = sum(v for (m, x), v in ann_vs_maj[a].items() if m != x)
        tot = sum(ann_vs_maj[a].values())
        lines.append(f"- {a}: {100*(1-off/max(tot,1)):.1f}% match with majority")
    (C.HERE / "agreement_report.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"Fleiss κ={fk:.3f} | ICC(intensity)={icc:.3f} | pairwise {pk}")
    print(f"labeled {sum(1 for x in records if x['register'])} → labels.jsonl ; dropped {len(dis)}")
    print(f"GPT-outlier sensitivity: C+G changes {changed} labels ({100*changed/max(len(records),1):.1f}%)")
    print("per-register:", dict(counts))
    print("wrote agreement_report.md, disagreements.csv, human_check.csv")


if __name__ == "__main__":
    main()
