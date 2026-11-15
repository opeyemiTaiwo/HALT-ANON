#!/usr/bin/env python3
"""
Step 14 - core analyses for the ICLR 2027 author response.

Runs on CPU from the released benchmark table alone (report text, aggregated
labels, splits). No per-judge verdicts, human labels or GPU needed.

Answers:
  A9   truncation rate overall and per source; LOSO on untruncated reports (4ntN Q1)
  A10  within-source AUC (4ntN Q2)
  A4   macro with H1 excluded vs H1/H5/H6 excluded (AiSX Q1)
  A5   strict (source- and video-disjoint) LOSO per fold, type, n, prevalence;
       paired bootstrap clustered by video for the fabrication-minus-other gap,
       the per-fold ratio and the base-rate fraction; five video re-partitions
       of the standard split (AiSX Q2/Q3, 4ntN W1)
  A6   does a fold's drop track how far the held-out source's base rate is from
       the training sources' (4ntN W1)
  A12  PR-AUC, Brier, ECE (AiSX Q5)
  extra  TF-IDF vocabulary fitted on training text only, as a leakage check

TF-IDF and logistic-regression settings are identical to 01_baselines.py and
09_bootstrap_diff.py, so the main-split numbers reproduce the paper.

    python3 14_rebuttal_core.py --labels ../../results/benchmark_labels.csv.gz \
        --out ./rebuttal_out --n-boot 1000

Writes CSVs and REBUTTAL_CORE.md to --out. Every step shows a progress bar and
writes its CSV as soon as it finishes, so a disconnect loses at most one step.
On Colab, point --out at a Google Drive folder.
"""
import argparse, json, os, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from tqdm.auto import tqdm

warnings.filterwarnings("ignore")
H = ["H1", "H2", "H3", "H4", "H5", "H6"]
T = H + ["any_hallucination"]
FAB, OMI, DIS = ["H1", "H5", "H6"], ["H3"], ["H2", "H4"]
SRC = ["Claude", "GPT", "Gemini"]
CAP = 3000

ap = argparse.ArgumentParser()
ap.add_argument("--labels", default="../../results/benchmark_labels.csv.gz")
ap.add_argument("--out", default="./rebuttal_out")
ap.add_argument("--n-boot", type=int, default=1000)
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()
OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(args.seed)

df = pd.read_csv(args.labels)
df["model_output"] = df.model_output.fillna("")
df["truncated"] = (df.model_output_full_len > CAP).astype(int)
vid = df.video.to_numpy()
md = df.model.to_numpy()

# ---------------------------------------------------------------- A9 counts
tr = (df.groupby("model").truncated.agg(["mean", "sum", "count"])
      .rename(columns={"mean": "rate", "sum": "n_truncated", "count": "n"}))
tr.loc["ALL"] = [df.truncated.mean(), df.truncated.sum(), len(df)]
tr.to_csv(OUT / "A9_truncation_rate.csv")
print(tr)

# ---------------------------------------------------------------- features
VEC = dict(max_features=20000, ngram_range=(1, 2), min_df=5,
           sublinear_tf=True, strip_accents="unicode")
print("fitting TF-IDF on all text (as in the paper) ...", flush=True)
X = TfidfVectorizer(**VEC).fit_transform(df.model_output)


def fit_pred(tr_mask, te_mask, Xm=None, targets=T):
    """{target: score array over te rows}; None where a class is missing."""
    Xm = X if Xm is None else Xm
    out = {}
    for t in targets:
        y = df[t].to_numpy()
        if len(np.unique(y[tr_mask])) < 2 or len(np.unique(y[te_mask])) < 2:
            out[t] = None; continue
        c = LogisticRegression(max_iter=2000, class_weight="balanced",
                               random_state=42).fit(Xm[tr_mask], y[tr_mask])
        out[t] = c.predict_proba(Xm[te_mask])[:, 1]
    return out


def base_rate(tr_mask, te_mask, targets=T):
    """Text-blind control: training prevalence of the report's source LLM."""
    out = {}
    for t in targets:
        prev = df[tr_mask].groupby("model")[t].mean()
        out[t] = df.loc[te_mask, "model"].map(prev).to_numpy(float)
    return out


# Each condition is (name, train mask, test mask). Predictions are kept with
# their test-row indices so the bootstrap can resample by video.
conds = {}
std_tr = (df.split_random == "train").to_numpy()
std_te = (df.split_random == "test").to_numpy()
conds["standard"] = (std_tr, std_te)
for s in SRC:
    conds[f"loso_{s}"] = (md != s, md == s)
    # strict: other sources' training videos -> held source's test videos
    conds[f"strict_{s}"] = ((md != s) & std_tr, (md == s) & std_te)
    conds[f"within_{s}"] = ((md == s) & std_tr, (md == s) & std_te)
unt = df.truncated.to_numpy() == 0
conds["untrunc_standard"] = (std_tr & unt, std_te & unt)
for s in SRC:
    conds[f"untrunc_loso_{s}"] = ((md != s) & unt, (md == s) & unt)

# five further video-disjoint re-partitions of the standard split
videos = np.array(sorted(df.video.unique()))
n_te = df[std_te].video.nunique(); n_tr = df[std_tr].video.nunique()
for k in range(5):
    r = np.random.default_rng(1000 + k).permutation(videos)
    te_v, tr_v = set(r[:n_te]), set(r[n_te:n_te + n_tr])
    conds[f"repart{k}"] = (df.video.isin(tr_v).to_numpy(), df.video.isin(te_v).to_numpy())

P, IDX = {}, {}
pred_file = OUT / "predictions.npz"
for name, (a, b) in tqdm(conds.items(), desc="fitting conditions", unit="cond"):
    P[name] = fit_pred(a, b)
    IDX[name] = np.where(b)[0]
P["base_standard"] = base_rate(std_tr, std_te); IDX["base_standard"] = np.where(std_te)[0]

# leakage check: vocabulary and IDF fitted on training text only, LOSO
for s in tqdm(SRC, desc="train-only vocabulary", unit="fold"):
    a, b = md != s, md == s
    v = TfidfVectorizer(**VEC).fit(df.model_output[a])
    Xs = v.transform(df.model_output)
    P[f"trainvocab_loso_{s}"] = fit_pred(a, b, Xm=Xs); IDX[f"trainvocab_loso_{s}"] = np.where(b)[0]

np.savez_compressed(pred_file, **{f"{k}|{t}": (v if v is not None else np.array([]))
                                  for k, d in P.items() for t, v in d.items()},
                    **{f"IDX|{k}": v for k, v in IDX.items()})
print("predictions saved ->", pred_file)


# ---------------------------------------------------------------- point estimates
def auc(name, t, rows=None):
    p = P[name][t]
    if p is None:
        return np.nan
    y = df[t].to_numpy()[IDX[name]]
    if rows is not None:
        y, p = y[rows], p[rows]
    return roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan


def axes(vals):
    return {"fabrication": np.nanmean([vals[t] for t in FAB]),
            "omission": vals["H3"],
            "distortion": np.nanmean([vals[t] for t in DIS]),
            "macro": np.nanmean([vals[t] for t in H]),
            "macro_noH1": np.nanmean([vals[t] for t in H if t != "H1"]),
            "macro_noH1H5H6": np.nanmean([vals[t] for t in ["H2", "H3", "H4"]]),
            "ANY": vals["any_hallucination"]}


rows = []
for name in P:
    vals = {t: auc(name, t) for t in T}
    y_te = df.iloc[IDX[name]]
    r = {"condition": name, "n_test": len(IDX[name]),
         "n_test_videos": y_te.video.nunique()}
    r.update({t: vals[t] for t in T}); r.update(axes(vals))
    r.update({f"prev_{t}": y_te[t].mean() for t in T})
    rows.append(r)
pt = pd.DataFrame(rows).set_index("condition")
pt.to_csv(OUT / "point_estimates.csv")


def fold_mean(prefix):
    return pt.loc[[f"{prefix}_{s}" for s in SRC]].mean(numeric_only=True)


summary = pd.DataFrame({
    "standard": pt.loc["standard"], "loso_mean": fold_mean("loso"),
    "strict_mean": fold_mean("strict"), "within_mean": fold_mean("within"),
    "untrunc_standard": pt.loc["untrunc_standard"], "untrunc_loso_mean": fold_mean("untrunc_loso"),
    "trainvocab_loso_mean": fold_mean("trainvocab_loso"),
    "repart_mean": pt.loc[[f"repart{k}" for k in range(5)]].mean(numeric_only=True),
    "repart_sd": pt.loc[[f"repart{k}" for k in range(5)]].std(numeric_only=True),
    "base_standard": pt.loc["base_standard"]}).T
summary.to_csv(OUT / "summary.csv")

# ---------------------------------------------------------------- paired video-clustered bootstrap
# One draw of videos (with replacement) per resample, applied to every
# condition, so differences between conditions are paired.
vid_rows = {}
for name, ix in IDX.items():
    v = vid[ix]
    order = np.argsort(v, kind="stable")
    uv, start = np.unique(v[order], return_index=True)
    vid_rows[name] = dict(zip(uv, np.split(order, start[1:])))


def rows_for(name, draw):
    m = vid_rows[name]
    parts = [m[v] for v in draw if v in m]
    return np.concatenate(parts) if parts else np.array([], int)


def drops_from(std_vals, fold_vals):
    s = axes(std_vals); f = axes(fold_vals)
    d = {k: f[k] - s[k] for k in s}
    worst_other = min(d["omission"], d["distortion"])
    d["ratio"] = d["fabrication"] / worst_other if worst_other < 0 else np.nan
    d["gap"] = d["fabrication"] - np.mean([d["omission"], d["distortion"]])
    return d


rec = []
for b in tqdm(range(args.n_boot), desc="paired video bootstrap", unit="resample"):
    draw = rng.choice(videos, len(videos), replace=True)
    rr = {name: rows_for(name, draw) for name in IDX}
    a = {name: {t: auc(name, t, rr[name]) for t in T} for name in P}
    out = {"b": b}
    for fam in ["loso", "strict"]:
        fv = [a[f"{fam}_{s}"] for s in SRC]
        mean_fold = {t: np.nanmean([v[t] for v in fv]) for t in T}
        d = drops_from(a["standard"], mean_fold)
        out.update({f"{fam}_{k}": v for k, v in d.items()})
        for s, v in zip(SRC, fv):
            ds = drops_from(a["standard"], v)
            out.update({f"{fam}_{s}_{k}": ds[k] for k in ["fabrication", "omission", "distortion", "ratio", "gap"]})
    # paper's gap definition (09_bootstrap_diff): fab drop minus mean(H2,H3,H4) drop
    sv, lv = a["standard"], {t: np.nanmean([a[f"loso_{s}"][t] for s in SRC]) for t in T}
    out["loso_gap_paperdef"] = ((np.mean([lv[t] for t in FAB]) - np.mean([sv[t] for t in FAB]))
                                - (np.mean([lv[t] for t in ["H2", "H3", "H4"]]) - np.mean([sv[t] for t in ["H2", "H3", "H4"]])))
    for t in T:
        out[f"share_{t}"] = (a["base_standard"][t] - .5) / (a["standard"][t] - .5)
    rec.append(out)
    if (b + 1) % 100 == 0:
        pd.DataFrame(rec).to_csv(OUT / "bootstrap_draws.csv", index=False)
bs = pd.DataFrame(rec); bs.to_csv(OUT / "bootstrap_draws.csv", index=False)
d_ = bs.drop(columns="b")   # quantile skips NaN; works on every pandas version
ci = pd.DataFrame({"ci_low": d_.quantile(0.025), "median": d_.median(), "ci_high": d_.quantile(0.975)})
ci.to_csv(OUT / "bootstrap_ci.csv")

# ---------------------------------------------------------------- A6 base-rate distance vs drop
a6 = []
for s in SRC:
    for t in H:
        held = df.loc[md == s, t].mean(); rest = df.loc[md != s, t].mean()
        a6.append({"held_out": s, "target": t, "prev_held": held, "prev_train": rest,
                   "abs_prev_gap": abs(held - rest),
                   "drop": pt.loc[f"loso_{s}", t] - pt.loc["standard", t]})
a6 = pd.DataFrame(a6); a6.to_csv(OUT / "A6_baserate_distance.csv", index=False)
rho, p = spearmanr(a6.abs_prev_gap, -a6["drop"])

# ---------------------------------------------------------------- A12 PR-AUC, Brier, ECE
def ece(y, p, bins=10):
    e = np.linspace(0, 1, bins + 1); k = np.clip(np.digitize(p, e[1:-1]), 0, bins - 1)
    return sum(abs(y[k == i].mean() - p[k == i].mean()) * (k == i).mean() for i in range(bins) if (k == i).any())


a12 = []
for name in ["standard"] + [f"loso_{s}" for s in SRC]:
    for t in T:
        p_ = P[name][t]; y = df[t].to_numpy()[IDX[name]]
        a12.append({"condition": name, "target": t, "prevalence": y.mean(),
                    "pr_auc": average_precision_score(y, p_), "brier": brier_score_loss(y, p_),
                    "ece": ece(y, p_),
                    "fpr_at_recall80": float(((p_ >= np.quantile(p_[y == 1], .2)) & (y == 0)).sum() / (y == 0).sum())})
pd.DataFrame(a12).to_csv(OUT / "A12_prauc_calibration.csv", index=False)

# ---------------------------------------------------------------- report
f3 = lambda x: f"{x:.3f}"
L = ["# Rebuttal core analyses (TF-IDF + base-rate control)", "",
     f"Bootstrap: {args.n_boot} paired resamples of the 807 videos, each video carrying all its reports.", "",
     "## Truncation (A9)", tr.round(4).to_markdown(), "",
     "## Summary AUC by condition", summary[["H1", "H2", "H3", "H4", "H5", "H6", "any_hallucination",
                                             "fabrication", "omission", "distortion", "macro",
                                             "macro_noH1", "macro_noH1H5H6", "ANY"]].round(3).to_markdown(), "",
     "## Per condition (n, videos, AUC)", pt[["n_test", "n_test_videos"] + T].round(3).to_markdown(), "",
     "## Bootstrap intervals", ci.round(4).to_markdown(), "",
     f"## A6: |prevalence gap| vs drop, 18 fold-by-type cells: Spearman rho = {rho:.3f}, p = {p:.4f}",
     a6.round(3).to_markdown(index=False), ""]
(OUT / "REBUTTAL_CORE.md").write_text("\n".join(L))
print("\n".join(L[:12]))
print("done ->", OUT)
