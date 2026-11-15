#!/usr/bin/env python3
"""
Step 15 - paired, video-clustered bootstrap intervals for the subset
comparisons in step 14: untruncated reports (4ntN Q1), within-source
(4ntN Q2), and the train-only-vocabulary check. Reads predictions.npz
written by 14_rebuttal_core.py; refits nothing.

    python3 15_rebuttal_subsets.py --labels ../../results/benchmark_labels.csv.gz \
        --out ./rebuttal_out --n-boot 1000
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from tqdm.auto import tqdm

H = ["H1", "H2", "H3", "H4", "H5", "H6"]; T = H + ["any_hallucination"]
SRC = ["Claude", "GPT", "Gemini"]
ap = argparse.ArgumentParser()
ap.add_argument("--labels", default="../../results/benchmark_labels.csv.gz")
ap.add_argument("--out", default="./rebuttal_out")
ap.add_argument("--n-boot", type=int, default=1000)
args = ap.parse_args(); OUT = Path(args.out)

df = pd.read_csv(args.labels, usecols=["model", "video"] + T)
vid = df.video.to_numpy()
Z = np.load(OUT / "predictions.npz")
IDX = {k.split("|", 1)[1]: Z[k] for k in Z.files if k.startswith("IDX|")}
P = {n: {t: Z[f"{n}|{t}"] for t in T} for n in IDX}

COMP = {  # name: (reference condition(s), comparison condition(s))
    "untrunc_loso_vs_untrunc_standard": (["untrunc_standard"], [f"untrunc_loso_{s}" for s in SRC]),
    "within_vs_standard": (["standard"], [f"within_{s}" for s in SRC]),
    "trainvocab_loso_vs_standard": (["standard"], [f"trainvocab_loso_{s}" for s in SRC]),
}
need = sorted({c for a, b in COMP.values() for c in a + b})
vr = {}
for n in need:
    v = vid[IDX[n]]; o = np.argsort(v, kind="stable")
    u, s = np.unique(v[o], return_index=True); vr[n] = dict(zip(u, np.split(o, s[1:])))


def auc(n, t, rows):
    y = df[t].to_numpy()[IDX[n]][rows]; p = P[n][t][rows]
    return roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan


def axes(d):
    return {"fabrication": np.nanmean([d[t] for t in ["H1", "H5", "H6"]]), "omission": d["H3"],
            "distortion": np.nanmean([d["H2"], d["H4"]]), "ANY": d["any_hallucination"]}


def point(names, rows=None):
    vals = [{t: auc(n, t, np.arange(len(IDX[n])) if rows is None else rows[n]) for t in T} for n in names]
    return axes({t: np.nanmean([v[t] for v in vals]) for t in T})


def drops(ref, cmp_, rows=None):
    a, b = point(ref, rows), point(cmp_, rows)
    d = {k: b[k] - a[k] for k in a}
    w = min(d["omission"], d["distortion"])
    d["ratio"] = d["fabrication"] / w if w < 0 else np.nan
    return d


rng = np.random.default_rng(42); videos = np.unique(vid)
pt = {k: drops(*v) for k, v in COMP.items()}
rec = []
for b in tqdm(range(args.n_boot), desc="subset bootstrap", unit="resample"):
    draw = rng.choice(videos, len(videos), replace=True)
    rows = {}
    for n in need:
        parts = [vr[n][v] for v in draw if v in vr[n]]
        rows[n] = np.concatenate(parts)
    rec.append({f"{k}|{m}": x for k, v in COMP.items() for m, x in drops(*v, rows).items()})
bs = pd.DataFrame(rec)
res = pd.DataFrame([{"comparison": k, "quantity": m, "point": pt[k][m],
                     "ci_low": np.nanpercentile(bs[f"{k}|{m}"], 2.5),
                     "ci_high": np.nanpercentile(bs[f"{k}|{m}"], 97.5)}
                    for k in COMP for m in pt[k]])
res.to_csv(OUT / "subset_drops_ci.csv", index=False)
print(res.round(4).to_string(index=False))
