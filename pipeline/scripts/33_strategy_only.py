#!/usr/bin/env python3
"""
Step 33 - strategy-only baseline (CPU, about 10 minutes).

Asks whether knowing the prompting strategy alone predicts the hallucination
labels, the same way the generator-only baseline does for the generator.
Uses the same standard video-disjoint split, the same TF-IDF detector with a
training-only vocabulary, and the same video-clustered bootstrap (1,000
resamples, seed 42) as Table 2 (step 28, part a).

Three text-blind baselines, each returning a training-set hallucination rate:
  generator-only   rate of the report's generator           (reproduces Table 2)
  strategy-only    rate of the report's prompting strategy  (new)
  cell-only        rate of its generator x strategy cell    (both together)

For each target (H1-H6, any_hallucination) it reports each baseline's AUC,
TF-IDF's AUC, the share of TF-IDF's above-chance AUC that each baseline
reaches, and the paired difference "generator-only share minus strategy-only
share", all with video-clustered 95% intervals. It also reports how well
TF-IDF identifies the strategy from the text, next to the generator.

    python3 33_strategy_only.py --labels ../../results/benchmark_labels.csv.gz \
        --out ../../results/rebuttal/strategy_only

In Colab, point --out at a Google Drive folder so the results are kept.
Outputs: strategy_only.csv (one row per target) and strategy_id_accuracy.csv.
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score
from tqdm.auto import tqdm

H = ["H1", "H2", "H3", "H4", "H5", "H6"]; T = H + ["any_hallucination"]
VEC = dict(max_features=20000, ngram_range=(1, 2), min_df=5, sublinear_tf=True, strip_accents="unicode")
ap = argparse.ArgumentParser()
ap.add_argument("--labels", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--n_boot", type=int, default=1000)
a = ap.parse_args(); OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(a.labels); df["model_output"] = df.model_output.fillna("")
df["cell"] = df.model + " | " + df.technique
tr, te = (df.split_random == "train").to_numpy(), (df.split_random == "test").to_numpy()
print(f"train {tr.sum()} reports, test {te.sum()} reports; "
      f"{df.model.nunique()} generators, {df.technique.nunique()} strategies, {df.cell.nunique()} cells")

# TF-IDF fitted on training text only, as in Table 2
v = TfidfVectorizer(**VEC).fit(df.model_output[tr])
Xtr, Xte = v.transform(df.model_output[tr]), v.transform(df.model_output[te])
LR = lambda: LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)

# can the text identify the generator and the strategy?
ida = []
for col in tqdm(["model", "technique"], desc="identity classifiers"):
    pred = LogisticRegression(max_iter=3000).fit(Xtr, df[col][tr]).predict(Xte)
    ida.append({"identity": "generator" if col == "model" else "strategy",
                "n_classes": df[col].nunique(), "accuracy": accuracy_score(df[col][te], pred),
                "chance": 1 / df[col].nunique()})
ID = pd.DataFrame(ida); ID.to_csv(OUT / "strategy_id_accuracy.csv", index=False)
print(ID.round(3).to_string(index=False))

# scores: three text-blind baselines and the TF-IDF detector
B = {"generator": "model", "strategy": "technique", "cell": "cell"}
y = {t: df[t].to_numpy()[te] for t in T}
P = {b: {} for b in B}; PF = {}
for t in tqdm(T, desc="fit detectors and baselines"):
    for b, col in B.items():
        rate = df.loc[tr].groupby(col)[t].mean()
        P[b][t] = df[col][te].map(rate).to_numpy()
    PF[t] = LR().fit(Xtr, df[t].to_numpy()[tr]).predict_proba(Xte)[:, 1]
assert all(np.isfinite(P[b][t]).all() for b in B for t in T), "a test group has no training reports"

def stats(ix):
    out = {}
    for t in T:
        f = roc_auc_score(y[t][ix], PF[t][ix]); r = {"tfidf": f}
        for b in B:
            r[b] = roc_auc_score(y[t][ix], P[b][t][ix]); r[b + "_share"] = (r[b] - .5) / (f - .5)
        r["gen_minus_strat_share"] = r["generator_share"] - r["strategy_share"]
        out[t] = r
    return out

vid = df.video.to_numpy()[te]; uv = np.unique(vid); grp = {u: np.where(vid == u)[0] for u in uv}
pt = stats(np.arange(len(vid))); rng = np.random.default_rng(42); boot = {t: [] for t in T}
for _ in tqdm(range(a.n_boot), desc="bootstrap videos"):
    d = rng.choice(uv, len(uv)); s = stats(np.concatenate([grp[u] for u in d]))
    for t in T: boot[t].append(s[t])

rows = []
for t in T:
    bt = pd.DataFrame(boot[t]); r = {"target": t, "auc_tfidf": pt[t]["tfidf"]}
    for b in B:
        r[f"auc_{b}_only"] = pt[t][b]
        r[f"{b}_share"] = pt[t][b + "_share"]
        r[f"{b}_share_lo"], r[f"{b}_share_hi"] = bt[b + "_share"].quantile([.025, .975])
    r["gen_minus_strat_share"] = pt[t]["gen_minus_strat_share"]
    r["gen_minus_strat_lo"], r["gen_minus_strat_hi"] = bt["gen_minus_strat_share"].quantile([.025, .975])
    rows.append(r)
R = pd.DataFrame(rows); R.to_csv(OUT / "strategy_only.csv", index=False)
show = R[["target", "auc_tfidf", "auc_generator_only", "generator_share", "auc_strategy_only",
          "strategy_share", "strategy_share_lo", "strategy_share_hi", "auc_cell_only", "cell_share",
          "gen_minus_strat_share", "gen_minus_strat_lo", "gen_minus_strat_hi"]]
print(show.round(3).to_string(index=False))
print(f"\nSaved {OUT / 'strategy_only.csv'} and {OUT / 'strategy_id_accuracy.csv'}")
