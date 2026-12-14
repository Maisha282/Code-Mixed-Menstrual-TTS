"""
Step 1 — Register labels via 3 independent LLM annotators (Claude / Gemini / GPT),
each called ONE sentence at a time, temperature 0, no history, no cross-visibility.
Reads the taxonomy from RUBRIC.md. Strict JSON {register, intensity}. Per-row per-annotator
disk cache (re-runs skip completed cells). Never samples the test 1,000.

    export OPENROUTER_API_KEY="sk-or-..."
    python label_registers.py --pilot 100      # -> Fleiss' kappa (revise rubric if <0.6)
    python label_registers.py --n 1200         # full run -> labels.jsonl + disagreements + kappa

All annotators go through OpenRouter (one key); model ids configurable via env
ANNOTATOR_CLAUDE / ANNOTATOR_GEMINI / ANNOTATOR_GPT.
"""
import argparse, json, os, re, sys, time, hashlib, random, collections
from pathlib import Path
import requests
import numpy as np

import config as C
sys.path.insert(0, str(C.REPO / "Evaluation"))
import evaluate_audit as EA   # get_key, ENDPOINT, MAX_RETRIES, _extract_json

REGISTERS = ["compassion", "reassurance", "alert", "encouragement", "neutral"]
CACHE = C.HERE / "label_cache"
RUBRIC = (C.HERE / "RUBRIC.md").read_text(encoding="utf-8")

ANNOTATORS = [
    ("claude", os.environ.get("ANNOTATOR_CLAUDE", "anthropic/claude-haiku-4.5")),
    ("gpt",    os.environ.get("ANNOTATOR_GPT",    "openai/gpt-4o-mini")),
    ("gemini", os.environ.get("ANNOTATOR_GEMINI", "google/gemini-3.5-flash")),
]

PROMPT = """You are labelling one sentence from a Bangla-English menstrual-health TTS system.
Use ONLY this rubric to choose exactly ONE register and an intensity in [0,1].

--- RUBRIC ---
{rubric}
--- END RUBRIC ---

SENTENCE: {sentence}

Return STRICT JSON only, no prose:
{{"register": "compassion|reassurance|alert|encouragement|neutral", "intensity": <float 0..1>}}"""


# ── template-diverse sampling from the 5,000 in-domain TRAINING sentences ──────
def load_indomain():
    rows = [json.loads(l) for l in open(C.TRAIN_META, encoding="utf-8") if l.strip()]
    return [r["text"].strip() for r in rows if "menstrual" in r.get("audio", "")]

def signature(t):
    # strip English tokens + digits -> coarse Bangla frame; dedup near-duplicate templates
    b = re.sub(r"[A-Za-z0-9]+", "", t)
    return " ".join(b.split()[:6])

def diverse_sample(sents, n, per_frame=3, seed=0):
    random.seed(seed); random.shuffle(sents)
    by = collections.defaultdict(list)
    for s in sents:
        by[signature(s)].append(s)
    out = []
    for frame, group in by.items():
        out.extend(group[:per_frame])
    random.shuffle(out)
    return out[:n]


# ── one annotator call (OpenRouter, cached) ───────────────────────────────────
def rid_of(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]

def annotate(session, key, name, model, text):
    cdir = CACHE / name; cdir.mkdir(parents=True, exist_ok=True)
    cf = cdir / f"{rid_of(text)}.json"
    if cf.exists():
        return json.loads(cf.read_text(encoding="utf-8"))
    payload = {"model": model, "temperature": 0,
               "messages": [{"role": "user", "content": PROMPT.format(rubric=RUBRIC, sentence=text)}]}
    headers = {"Authorization": f"Bearer {key}", "X-Title": "CodeMixedTTS"}
    for attempt in range(1, EA.MAX_RETRIES + 1):
        r = session.post(EA.ENDPOINT, headers=headers, json=payload, timeout=120)
        if r.status_code == 200:
            content = r.json()["choices"][0]["message"]["content"]
            p = EA._extract_json(content) or {}
            reg = p.get("register") if p.get("register") in REGISTERS else None
            try: inten = float(p.get("intensity"))
            except Exception: inten = None
            rec = {"register": reg, "intensity": inten}
            cf.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
            return rec
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(min(attempt * 5, 60)); continue
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:150]}")
    raise RuntimeError("retries exhausted")


# ── Fleiss' kappa over the 3 annotators' register choices ─────────────────────
def fleiss_kappa(labels, R=None):   # labels: list of [reg per annotator]; R = #annotators
    cats = REGISTERS
    N = len(labels); k = len(cats)
    if R is None:
        R = max((len(r) for r in labels), default=0)
    M = np.zeros((N, k), int)
    for i, row in enumerate(labels):
        for lab in row:
            if lab in cats:
                M[i, cats.index(lab)] += 1
    n = M.sum(1)
    valid = n == R
    M = M[valid]
    if len(M) == 0 or R < 2:
        return float("nan")
    P_i = ((M**2).sum(1) - R) / (R * (R - 1))    # generalized to any R (R=2 -> Cohen-equivalent)
    P_bar = P_i.mean()
    p_j = M.sum(0) / (len(M) * R)
    P_e = (p_j**2).sum()
    return float((P_bar - P_e) / (1 - P_e + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", type=int, default=0)
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--annotators", default=None,
                    help="comma list to restrict (e.g. 'gpt,gemini' to run only the paid ones)")
    ap.add_argument("--workers", type=int, default=8, help="concurrent API calls")
    args = ap.parse_args()

    active = ANNOTATORS
    if args.annotators:
        want = set(args.annotators.split(","))
        active = [(n, m) for n, m in ANNOTATORS if n in want]
    names = [n for n, _ in active]

    sents = diverse_sample(load_indomain(), args.pilot or args.n, seed=args.seed)
    print(f"annotating {len(sents)} sentences x annotators={names} (workers={args.workers})")
    key = EA.get_key(); session = requests.Session()

    # concurrent annotation over the (sentence x annotator) grid; annotate() is cache-first
    from concurrent.futures import ThreadPoolExecutor
    grid = [(i, text, name, model) for i, text in enumerate(sents) for name, model in active]
    results = collections.defaultdict(dict)  # i -> {name: rec}
    done = [0]
    def do(t):
        i, text, name, model = t
        try: rec = annotate(session, key, name, model, text)
        except Exception as e: rec = {"register": None, "intensity": None}
        return i, name, rec
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, name, rec in ex.map(do, grid):
            results[i][name] = rec
            done[0] += 1
            if done[0] % 100 == 0: print(f"  {done[0]}/{len(grid)} calls", flush=True)

    triples, records = [], []
    for i, text in enumerate(sents):
        row = results[i]
        regs = [row.get(n, {}).get("register") for n in names]
        intens = [row.get(n, {}).get("intensity") for n in names if row.get(n, {}).get("intensity") is not None]
        triples.append(regs)
        vote = collections.Counter([r for r in regs if r]).most_common(1)
        maj = vote[0][0] if vote and vote[0][1] >= 2 else None
        records.append({"id": rid_of(text), "text": text, "register": maj,
                        "intensity": float(np.median(intens)) if intens else None,
                        "votes": regs})

    R = len(active)
    kappa = fleiss_kappa(triples, R)
    kname = "Fleiss'" if R > 2 else "Cohen-equivalent"
    print(f"\n{kname} kappa (register, {R} annotators): {kappa:.3f}")
    if args.pilot:
        agree = sum(len(set(t)) == 1 for t in triples)
        print(f"pilot n={len(sents)}: full agreement {agree}/{len(sents)} = {100*agree/len(sents):.0f}%")
        # per-annotator distribution
        print("\nper-annotator register distribution:")
        for j, nm in enumerate(names):
            c = collections.Counter(t[j] for t in triples if t[j])
            print(f"  {nm:>8}: " + "  ".join(f"{r[:5]} {c.get(r,0)}" for r in REGISTERS))
        # pairwise confusion (annotator 0 rows x annotator 1 cols)
        if R >= 2:
            idx = {r: i for i, r in enumerate(REGISTERS)}
            Cm = np.zeros((len(REGISTERS), len(REGISTERS)), int)
            for t in triples:
                if t[0] in idx and t[1] in idx:
                    Cm[idx[t[0]], idx[t[1]]] += 1
            print(f"\nconfusion  {names[0]} (rows) x {names[1]} (cols):")
            print("               " + " ".join(f"{r[:5]:>6}" for r in REGISTERS))
            for i, r in enumerate(REGISTERS):
                print(f"  {r:>13} " + " ".join(f"{Cm[i,j]:6d}" for j in range(len(REGISTERS))))
        print("\n  kappa >= 0.60 -> proceed to full run; else revise RUBRIC.md and re-pilot.")
        return

    # full outputs
    import csv
    with open(C.HERE / "labels.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            if r["register"]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # COMPREHENSIVE CSV: every annotator's register + intensity, plus majority + median
    cols = ["id", "text"]
    for nm in names:
        cols += [f"{nm}_register", f"{nm}_intensity"]
    cols += ["majority_register", "median_intensity", "n_agree", "unanimous"]
    with open(C.HERE / "labels_full.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(cols)
        for i, r in enumerate(records):
            row = [r["id"], r["text"]]
            for nm in names:
                rec = results[i].get(nm, {})
                row += [rec.get("register"), rec.get("intensity")]
            regs = [v for v in r["votes"] if v]
            n_agree = max(collections.Counter(regs).values()) if regs else 0
            row += [r["register"], r["intensity"], n_agree, int(len(set(regs)) == 1 and len(regs) == len(names))]
            w.writerow(row)

    with open(C.HERE / "disagreements.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["id", "text"] + names)
        for r in records:
            if len(set(v for v in r["votes"] if v)) == len(names):   # all-different (3-way)
                w.writerow([r["id"], r["text"], *r["votes"]])
    counts = collections.Counter(r["register"] for r in records if r["register"])
    print("\nper-register counts (majority-vote):")
    for reg in REGISTERS:
        flag = "  << top-up (<150)" if counts[reg] < 150 else ""
        print(f"  {reg:>14}: {counts[reg]:4d}{flag}")
    disagree3 = sum(len(set(v for v in r["votes"] if v)) == 3 for r in records)
    print(f"\n3-way disagreement rate: {disagree3}/{len(records)} = {100*disagree3/len(records):.1f}%")
    print(f"labeled {sum(1 for r in records if r['register'])} -> labels.jsonl ; kappa={kappa:.3f}")


if __name__ == "__main__":
    main()
