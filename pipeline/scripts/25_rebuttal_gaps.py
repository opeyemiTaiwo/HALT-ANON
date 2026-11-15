#!/usr/bin/env python3
"""
Step 25 - three remaining reviewer checks (AiSX Q3, Q4 and W1).

  (1) Base-rate fraction across partitions and aggregation levels (AiSX Q3).
      For the standard split and the five further video-disjoint re-partitions
      produced by step 14, the text-blind base rate is refitted on each
      partition's training rows and compared with that partition's TF-IDF
      AUC. Reported per type and per axis (fabrication = mean of H1, H5, H6
      AUCs; omission = H3; distortion = mean of H2, H4), with a video bootstrap
      on the standard split.
  (2) Length association with video fixed effects (AiSX Q4). Log length is
      residualised on source, prompting strategy, truncation AND video, so
      only within-video variation remains; panel and human AUC are compared
      on the same rater-agreed rows, paired bootstrap over videos.
  (3) Panel agreement with each individual rater on all 130 reports (AiSX W1),
      not only on rows where the two raters agree, with video bootstrap.

    python3 25_rebuttal_gaps.py --pred ./rebuttal_out/predictions.npz \
        --rater-a Rater-A-scores-807.xlsx --rater-b Rater-B-scores-807.xlsx \
        --out ./rebuttal_out/gaps
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, cohen_kappa_score
from tqdm.auto import tqdm

H = ["H1", "H2", "H3", "H4", "H5", "H6"]
AX = {"fabrication": ["H1", "H5", "H6"], "omission": ["H3"], "distortion": ["H2", "H4"]}
JOIN = ["model", "technique", "video"]
ap = argparse.ArgumentParser()
ap.add_argument("--labels", default="../../results/benchmark_labels.csv.gz")
ap.add_argument("--pred", default="./rebuttal_out/predictions.npz")
ap.add_argument("--rater-a", required=True); ap.add_argument("--rater-b", required=True)
ap.add_argument("--panel", default=None, help="optional; default derives the released labels from --labels")
ap.add_argument("--out", default="./rebuttal_out/gaps")
ap.add_argument("--n-boot", type=int, default=1000)
args = ap.parse_args(); OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------- (1) base-rate fraction
df = pd.read_csv(args.labels)
P = np.load(args.pred, allow_pickle=True)
std_tr = (df.split_random == "train").to_numpy(); std_te = (df.split_random == "test").to_numpy()
videos = np.array(sorted(df.video.unique()))
n_te = df[std_te].video.nunique(); n_tr = df[std_tr].video.nunique()
parts = {"standard": (std_tr, std_te)}
for k in range(5):  # identical construction to step 14
    r = np.random.default_rng(1000 + k).permutation(videos)
    te_v, tr_v = set(r[:n_te]), set(r[n_te:n_te + n_tr])
    parts[f"repart{k}"] = (df.video.isin(tr_v).to_numpy(), df.video.isin(te_v).to_numpy())


def fractions(name, rows=None):
    tr, te = parts[name]; idx = np.where(te)[0]
    sel = np.arange(len(idx)) if rows is None else rows
    out, a_t, a_b = {}, {}, {}
    for h in H:
        y = df[h].to_numpy()[idx][sel]
        prev = df[tr].groupby("model")[h].mean()
        base = df.loc[te, "model"].map(prev).to_numpy(float)[sel]
        tf = P[f"{name}|{h}"][sel]
        a_t[h], a_b[h] = roc_auc_score(y, tf), roc_auc_score(y, base)
        out[h] = (a_b[h] - .5) / (a_t[h] - .5)
    for ax, hs in AX.items():
        t = np.mean([a_t[h] for h in hs]); b = np.mean([a_b[h] for h in hs])
        out[ax] = (b - .5) / (t - .5)
    return out


pt = pd.DataFrame({n: fractions(n) for n in parts}).T
summ = pd.DataFrame({"standard": pt.loc["standard"], "mean_6": pt.mean(), "sd_6": pt.std(),
                     "min_6": pt.min(), "max_6": pt.max()})
te_vid = df.video.to_numpy()[std_te]; uv = np.unique(te_vid)
vr = {v: np.where(te_vid == v)[0] for v in uv}
rng = np.random.default_rng(42); bs = []
for _ in tqdm(range(args.n_boot), desc="base-rate bootstrap", unit="resample"):
    d = rng.choice(uv, len(uv), replace=True)
    bs.append(fractions("standard", np.concatenate([vr[v] for v in d])))
bs = pd.DataFrame(bs)
summ["ci_low"] = bs.quantile(.025); summ["ci_high"] = bs.quantile(.975)
pt.to_csv(OUT / "baserate_fraction_by_partition.csv")
summ.to_csv(OUT / "baserate_fraction_summary.csv")
print("\nBase-rate fraction (standard split, interval; spread over 6 partitions)")
print(summ.round(3).to_string())

# ------------------------------------------------------------- (2)+(3) human subset
ra, rb = (pd.read_excel(f) for f in (args.rater_a, args.rater_b))
if args.panel:
    pa = pd.read_excel(args.panel)
else:  # released (AND-rule) labels for the same 130 reports
    pa = ra[JOIN].merge(df[JOIN + H], on=JOIN, how="left", validate="one_to_one")
    pa = pa.rename(columns={h: f"panel_{h}" for h in H})
assert (ra[JOIN].values == rb[JOIN].values).all() and (ra[JOIN].values == pa[JOIN].values).all()
bench = pd.read_csv(args.labels, usecols=JOIN + ["model_output", "model_output_full_len"])
m = pa[JOIN].merge(bench, on=JOIN, how="left", validate="one_to_one")
words = m.model_output.fillna("").str.split().str.len().to_numpy(float)
Z = pd.get_dummies(m[["model", "technique", "video"]], drop_first=True).astype(float)
Z["trunc"] = (m.model_output_full_len > 3000).astype(float); Z.insert(0, "const", 1.0)
y = np.log1p(words); resid = y - Z.to_numpy() @ np.linalg.lstsq(Z.to_numpy(), y, rcond=None)[0]
vid = m.video.to_numpy()
multi = pd.Series(vid).map(pd.Series(vid).value_counts()).to_numpy() > 1  # within-video variation exists


def auc(l, x):
    return roc_auc_score(l, x) if len(np.unique(l)) == 2 else np.nan


def kap(a, b):
    return cohen_kappa_score(a, b) if len(np.unique(np.r_[a, b])) > 1 else np.nan


def hstats(rows):
    o = {}
    for h in H:
        a, b, p = (x[f"{k}_{h}"].to_numpy()[rows] for x, k in ((ra, "human"), (rb, "human"), (pa, "panel")))
        ag = (a == b) & multi[rows]
        o[f"{h}|fe_panel"] = auc(p[ag], resid[rows][ag]); o[f"{h}|fe_human"] = auc(a[ag], resid[rows][ag])
        o[f"{h}|fe_gap"] = o[f"{h}|fe_panel"] - o[f"{h}|fe_human"]
        o[f"{h}|kappa_panel_raterA"] = kap(p, a); o[f"{h}|kappa_panel_raterB"] = kap(p, b)
        o[f"{h}|kappa_panel_mean_rater"] = np.nanmean([o[f"{h}|kappa_panel_raterA"], o[f"{h}|kappa_panel_raterB"]])
        o[f"{h}|kappa_raterA_raterB"] = kap(a, b)
        o[f"{h}|n_fe"] = int(ag.sum())
    return o


allr = np.arange(len(m)); hp = hstats(allr)
hv = np.unique(vid); hvr = {v: np.where(vid == v)[0] for v in hv}
rec = []
for _ in tqdm(range(args.n_boot), desc="human-subset bootstrap", unit="resample"):
    d = rng.choice(hv, len(hv), replace=True)
    rec.append(hstats(np.concatenate([hvr[v] for v in d])))
hb = pd.DataFrame(rec)
res = pd.DataFrame([{"type": k.split("|")[0], "quantity": k.split("|")[1], "point": hp[k],
                     "ci_low": np.nanpercentile(hb[k], 2.5), "ci_high": np.nanpercentile(hb[k], 97.5)}
                    for k in hp if not k.endswith("n_fe")])
res.to_csv(OUT / "human_subset_checks.csv", index=False)
print(f"\nHuman subset: {len(m)} reports, {len(hv)} videos, {multi.sum()} reports in videos with >1 report")
print({h: hp[f'{h}|n_fe'] for h in H})
print(res.round(3).to_string(index=False))
