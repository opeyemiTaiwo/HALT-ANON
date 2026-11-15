#!/usr/bin/env python3
"""
Step 17 - length association, panel vs human labels (AiSX Q4).

On the 130-report human-validated subset:
  (a) reproduce Table 4 (panel AUC on all 130, human AUC on rater-agreed rows);
  (b) same-sample version: panel and human AUC both on the rater-agreed rows;
  (c) within-source: AUC computed inside each source LLM, averaged with weights;
  (d) adjusted: report length residualised on source, prompting strategy and
      truncation (OLS), then the AUC of the residual against each label.
Paired bootstrap over videos for every panel-minus-human gap.

    python3 17_rebuttal_length.py --rater-a Rater-A-scores-807.xlsx --rater-b Rater-B-scores-807.xlsx \
        --labels ../../results/benchmark_labels.csv.gz --out ./rebuttal_out
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from tqdm.auto import tqdm

H = ["H1", "H2", "H3", "H4", "H5", "H6"]
JOIN = ["model", "technique", "video"]
ap = argparse.ArgumentParser()
ap.add_argument("--rater-a", required=True); ap.add_argument("--rater-b", required=True)
ap.add_argument("--panel", default=None, help="optional; default derives the released labels from --labels")
ap.add_argument("--labels", default="../../results/benchmark_labels.csv.gz")
ap.add_argument("--out", default="./rebuttal_out"); ap.add_argument("--n-boot", type=int, default=2000)
args = ap.parse_args(); OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=True)

ra, rb = (pd.read_excel(f) for f in (args.rater_a, args.rater_b))
if args.panel:
    pa = pd.read_excel(args.panel)
else:  # released (AND-rule) labels for the same 130 reports, as reported in the paper
    _lab = pd.read_csv(args.labels, usecols=JOIN + H)
    pa = ra[JOIN].merge(_lab, on=JOIN, how="left", validate="one_to_one").rename(columns={h: f"panel_{h}" for h in H})
assert (ra[JOIN].values == rb[JOIN].values).all() and (ra[JOIN].values == pa[JOIN].values).all()
bench = pd.read_csv(args.labels, usecols=JOIN + ["model_output", "model_output_full_len"])
m = pa[JOIN].merge(bench, on=JOIN, how="left", validate="one_to_one")
m["model_output"] = m.model_output.fillna("")
words = m.model_output.str.split().str.len().to_numpy(float)
trunc = (m.model_output_full_len > 3000).astype(float).to_numpy()
# residualise log length on source, strategy and truncation
Z = pd.get_dummies(m[["model", "technique"]], drop_first=True).astype(float)
Z["trunc"] = trunc; Z.insert(0, "const", 1.0)
y = np.log1p(words); beta = np.linalg.lstsq(Z.to_numpy(), y, rcond=None)[0]
resid = y - Z.to_numpy() @ beta
src = m.model.to_numpy(); vid = m.video.to_numpy()


def auc(lbl, x, rows):
    l, xx = lbl[rows], x[rows]
    return roc_auc_score(l, xx) if len(np.unique(l)) == 2 else np.nan


def within_auc(lbl, x, rows):
    vals, wts = [], []
    for s in np.unique(src):
        r = rows[src[rows] == s]
        a = auc(lbl, x, r)
        if not np.isnan(a):
            vals.append(a); wts.append(len(r))
    return np.average(vals, weights=wts) if vals else np.nan


def stats(rows_all):
    out = {}
    for h in H:
        a, b = ra[f"human_{h}"].to_numpy(), rb[f"human_{h}"].to_numpy()
        p = pa[f"panel_{h}"].to_numpy()
        agreed = rows_all[(a == b)[rows_all]]
        out[f"{h}|table4_panel"] = auc(p, words, rows_all)
        out[f"{h}|table4_human"] = auc(a, words, agreed)
        out[f"{h}|same_panel"] = auc(p, words, agreed)
        out[f"{h}|same_human"] = out[f"{h}|table4_human"]
        out[f"{h}|within_panel"] = within_auc(p, words, agreed)
        out[f"{h}|within_human"] = within_auc(a, words, agreed)
        out[f"{h}|adj_panel"] = auc(p, resid, agreed)
        out[f"{h}|adj_human"] = auc(a, resid, agreed)
        for k in ["table4", "same", "within", "adj"]:
            out[f"{h}|{k}_gap"] = out[f"{h}|{k}_panel"] - out[f"{h}|{k}_human"]
        out[f"{h}|n_agreed"] = len(agreed)
    return out


allrows = np.arange(len(m)); pt = stats(allrows)
uv = np.unique(vid); vr = {v: np.where(vid == v)[0] for v in uv}
rng = np.random.default_rng(42); rec = []
for _ in tqdm(range(args.n_boot), desc="length bootstrap", unit="resample"):
    d = rng.choice(uv, len(uv), replace=True)
    rec.append(stats(np.concatenate([vr[v] for v in d])))
bs = pd.DataFrame(rec)
res = pd.DataFrame([{"type": k.split("|")[0], "quantity": k.split("|")[1], "point": pt[k],
                     "ci_low": np.nanpercentile(bs[k], 2.5), "ci_high": np.nanpercentile(bs[k], 97.5)}
                    for k in pt if not k.endswith("n_agreed")])
res.to_csv(OUT / "A7_length_gap.csv", index=False)
print(f"130 reports, {len(uv)} videos; sources {pd.Series(src).value_counts().to_dict()}")
print(res[res.quantity.str.endswith(("gap", "panel", "human"))].round(3).to_string(index=False))
