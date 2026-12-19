#!/usr/bin/env python3
"""
Step 28 - three integrity checks (CPU, about 12 minutes).

(a) Base-rate table (Table 3) with the TF-IDF vocabulary fitted on training
    text only, with video-clustered 95% intervals (1,000 resamples).
(b) Held-out-source ratio, training-only vocabulary, without the 4 reports
    whose Gemini judgment failed (label from the other judge alone).
(c) The same, without reports above the 99th percentile of length.

    python3 28_sensitivity_checks.py --labels ../../results/benchmark_labels.csv.gz \
        --judges ../../data/panel_raw_judge_labels_full.csv --out rebuttal/checks
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score
from tqdm.auto import tqdm

H = ["H1", "H2", "H3", "H4", "H5", "H6"]; T = H + ["any_hallucination"]
FAB, DIS = ["H1", "H5", "H6"], ["H2", "H4"]; SRC = ["Claude", "GPT", "Gemini"]
VEC = dict(max_features=20000, ngram_range=(1, 2), min_df=5, sublinear_tf=True, strip_accents="unicode")
ap = argparse.ArgumentParser()
ap.add_argument("--labels", required=True); ap.add_argument("--judges", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args(); OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(a.labels); df["model_output"] = df.model_output.fillna("")
raw = pd.read_csv(a.judges)
fail = raw[(raw[H] == -1).any(axis=1)][["model", "technique", "video"]].drop_duplicates().assign(single_judge=True)
df = df.merge(fail, on=["model", "technique", "video"], how="left"); df["single_judge"] = df.single_judge.fillna(False).astype(bool)
tr, te = (df.split_random == "train").to_numpy(), (df.split_random == "test").to_numpy()
md = df.model.to_numpy(); L = df.model_output.str.len().to_numpy()
LR = lambda: LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)

# (a) ------------------------------------------------------------------------
v = TfidfVectorizer(**VEC).fit(df.model_output[tr]); Xtr, Xte = v.transform(df.model_output[tr]), v.transform(df.model_output[te])
acc = accuracy_score(df.model[te], LogisticRegression(max_iter=3000).fit(Xtr, df.model[tr]).predict(Xte))
yte = {t: df[t].to_numpy()[te] for t in T}; pb, pf = {}, {}
for t in tqdm(T, desc="(a) base-rate table"):
    pb[t] = df.model[te].map(df.loc[tr].groupby("model")[t].mean()).to_numpy()
    pf[t] = LR().fit(Xtr, df[t].to_numpy()[tr]).predict_proba(Xte)[:, 1]
vid = df.video.to_numpy()[te]; uv = np.unique(vid); grp = {u: np.where(vid == u)[0] for u in uv}
def frac(ix):
    return {t: (roc_auc_score(yte[t][ix], pb[t][ix]), roc_auc_score(yte[t][ix], pf[t][ix])) for t in T}
pt = frac(np.arange(len(vid))); rng = np.random.default_rng(42); bs = []
for _ in tqdm(range(1000), desc="(a) bootstrap videos"):
    d = rng.choice(uv, len(uv)); f = frac(np.concatenate([grp[u] for u in d]))
    bs.append({t: (x[0] - .5) / (x[1] - .5) for t, x in f.items()})
bs = pd.DataFrame(bs)
A = pd.DataFrame([{"target": t, "auc_base_rate": pt[t][0], "auc_tfidf_trainvocab": pt[t][1],
                   "fraction": (pt[t][0] - .5) / (pt[t][1] - .5), "ci_low": bs[t].quantile(.025), "ci_high": bs[t].quantile(.975)} for t in T])
A.to_csv(OUT / "baserate_trainvocab.csv", index=False)
print("source-classifier accuracy:", round(acc, 3)); print(A.round(3).to_string(index=False))

# (b), (c) -------------------------------------------------------------------
def ratio(keep):
    conds = {"standard": (tr & keep, te & keep)} | {f"loso_{s}": ((md != s) & keep, (md == s) & keep) for s in SRC}
    R = {}
    for k, (p, q) in tqdm(conds.items(), desc="fits", leave=False):
        vv = TfidfVectorizer(**VEC).fit(df.model_output[p]); Xp, Xq = vv.transform(df.model_output[p]), vv.transform(df.model_output[q])
        R[k] = {t: roc_auc_score(df[t].to_numpy()[q], LR().fit(Xp, df[t].to_numpy()[p]).predict_proba(Xq)[:, 1]) for t in T}
    ax = lambda r: {"fab": np.mean([r[t] for t in FAB]), "omi": r["H3"], "dis": np.mean([r[t] for t in DIS]), "any": r["any_hallucination"]}
    st = ax(R["standard"]); lo = ax({t: np.mean([R[f"loso_{s}"][t] for s in SRC]) for t in T}); d = {k: lo[k] - st[k] for k in st}
    return dict(n=int(keep.sum()), drop_fab=d["fab"], drop_omi=d["omi"], drop_dis=d["dis"],
                any_standard=st["any"], any_loso=lo["any"], ratio=d["fab"] / min(d["omi"], d["dis"]))
S = pd.DataFrame({"all reports": ratio(np.ones(len(df), bool)),
                  f"without {int(df.single_judge.sum())} single-judge reports": ratio(~df.single_judge.to_numpy()),
                  f"without {int((L > np.quantile(L, .99)).sum())} reports above 99th pct length": ratio(L <= np.quantile(L, .99))}).T
S.to_csv(OUT / "sensitivity_heldout_ratio.csv"); print(S.round(3).to_string())
