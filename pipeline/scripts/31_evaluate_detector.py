#!/usr/bin/env python3
"""
Step 31 - score your own hallucination detector on HALT's held-out-source protocol. CPU, seconds.

Train your detector four times and score the test reports of each condition:
  standard      train on split_random == "train", score split_random == "test"
  loso_Claude   train on reports NOT written by Claude, score Claude's reports
  loso_GPT      the same for GPT
  loso_Gemini   the same for Gemini
Write one CSV with a row per scored report:
  model, technique, video, condition, and a score column for each target you predict
  (any of H1..H6 and any_hallucination; higher = more likely hallucinated).

    python3 31_evaluate_detector.py --labels ../../results/benchmark_labels.csv.gz \
        --pred my_detector_predictions.csv --name "my detector" \
        --leaderboard ../../results/leaderboard.csv

Prints, and adds to the leaderboard: axis AUCs on the standard split and under
held-out source (mean of the three folds), the drops, the fabrication asymmetry
ratio (fabrication drop over the larger of the omission and distortion drops),
and binary AUC, with video-clustered 95% intervals (1,000 resamples).
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from tqdm.auto import tqdm

H = ["H1", "H2", "H3", "H4", "H5", "H6"]; T = H + ["any_hallucination"]
FAB, DIS = ["H1", "H5", "H6"], ["H2", "H4"]; SRC = ["Claude", "GPT", "Gemini"]
KEY = ["model", "technique", "video"]
COND = ["standard"] + [f"loso_{s}" for s in SRC]

ap = argparse.ArgumentParser()
ap.add_argument("--labels", required=True); ap.add_argument("--pred", required=True)
ap.add_argument("--name", required=True); ap.add_argument("--leaderboard", default=None)
ap.add_argument("--n-boot", type=int, default=1000)
a = ap.parse_args()

lab = pd.read_csv(a.labels, usecols=KEY + T + ["split_random"])
pred = pd.read_csv(a.pred)
miss = set(KEY + ["condition"]) - set(pred.columns)
if miss: raise SystemExit(f"--pred is missing columns: {sorted(miss)}")
targets = [t for t in T if t in pred.columns]
if not targets: raise SystemExit(f"--pred has no score column; name them {T}")

# check each condition scores exactly the reports the protocol asks for
expect = {"standard": lab[lab.split_random == "test"]} | {f"loso_{s}": lab[lab.model == s] for s in SRC}
D = {}
for c in COND:
    p = pred[pred.condition == c]
    if p.empty: raise SystemExit(f"--pred has no rows for condition '{c}'")
    if p.duplicated(KEY).any(): raise SystemExit(f"condition '{c}' scores some reports twice")
    d = expect[c].merge(p[KEY + targets], on=KEY, how="left", suffixes=("", "_score"), validate="one_to_one")
    n_missing = int(d[[f"{t}_score" for t in targets]].isna().any(axis=1).sum())
    if n_missing: raise SystemExit(f"condition '{c}': {n_missing} of {len(d)} required reports have no score")
    D[c] = d.reset_index(drop=True)

def axes(v):
    out = {}
    f = [v[t] for t in FAB if t in v]; o = [v["H3"]] if "H3" in v else []; d = [v[t] for t in DIS if t in v]
    if f: out["fabrication"] = np.mean(f)
    if o: out["omission"] = np.mean(o)
    if d: out["distortion"] = np.mean(d)
    if "any_hallucination" in v: out["ANY"] = v["any_hallucination"]
    return out

groups = {c: {v: ix.to_numpy() for v, ix in D[c].groupby("video").groups.items()} for c in COND}

def stats(draw=None):
    A = {}
    for c in COND:
        d = D[c]
        ix = np.arange(len(d)) if draw is None else np.concatenate([groups[c][v] for v in draw if v in groups[c]])
        A[c] = {t: roc_auc_score(d[t].to_numpy()[ix], d[f"{t}_score"].to_numpy()[ix]) for t in targets}
    st = axes(A["standard"]); lo = axes({t: np.mean([A[f"loso_{s}"][t] for s in SRC]) for t in targets})
    r = {}
    for q in st:
        r[f"standard_{q}"] = st[q]; r[f"loso_{q}"] = lo[q]; r[f"drop_{q}"] = lo[q] - st[q]
    if {"drop_fabrication", "drop_omission", "drop_distortion"} <= set(r):
        w = min(r["drop_omission"], r["drop_distortion"])
        r["ratio"] = r["drop_fabrication"] / w if w < 0 else np.nan
    return r

pt = stats()
videos = lab.video.unique(); rng = np.random.default_rng(42)
bs = pd.DataFrame([stats(rng.choice(videos, len(videos))) for _ in tqdm(range(a.n_boot), desc="bootstrap over videos")])
res = pd.DataFrame({"point": pd.Series(pt), "ci_low": bs.quantile(.025), "ci_high": bs.quantile(.975)})
print(f"\n{a.name}: targets scored {targets}\n"); print(res.round(3).to_string())

if a.leaderboard:
    row = {"detector": a.name} | {k: round(v, 4) for k, v in pt.items()} | \
          ({"ratio_ci": f"[{res.loc['ratio','ci_low']:.2f}, {res.loc['ratio','ci_high']:.2f}]"} if "ratio" in res.index else {})
    lb = Path(a.leaderboard)
    old = pd.read_csv(lb) if lb.exists() else pd.DataFrame()
    old = old[old.detector != a.name] if not old.empty else old
    new = pd.concat([old, pd.DataFrame([row])], ignore_index=True)
    if "loso_ANY" in new: new = new.sort_values("loso_ANY", ascending=False)
    new.to_csv(lb, index=False); print(f"\nleaderboard updated: {lb}")
