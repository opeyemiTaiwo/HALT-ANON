#!/usr/bin/env python3
"""
Step 24 - TF-IDF with the vocabulary and IDF fitted on training text only, on
the standard split and every held-out-source fold, so both sides of each drop
use the same protocol. The paper's TF-IDF fits its vocabulary on all report
text (transductive: no labels are seen). This checks that choice. CPU.

    python3 24_trainvocab.py --labels ../../results/benchmark_labels.csv.gz --out rebuttal/core
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from tqdm.auto import tqdm

H = ["H1", "H2", "H3", "H4", "H5", "H6"]; T = H + ["any_hallucination"]
FAB, DIS = ["H1", "H5", "H6"], ["H2", "H4"]; SRC = ["Claude", "GPT", "Gemini"]
VEC = dict(max_features=20000, ngram_range=(1, 2), min_df=5, sublinear_tf=True, strip_accents="unicode")
ap = argparse.ArgumentParser(); ap.add_argument("--labels", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--n-boot", type=int, default=1000)
a = ap.parse_args(); OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(a.labels); df["model_output"] = df.model_output.fillna("")
md, vid = df.model.to_numpy(), df.video.to_numpy()
tr_s, te_s = (df.split_random == "train").to_numpy(), (df.split_random == "test").to_numpy()
conds = {"standard": (tr_s, te_s)} | {f"loso_{s}": (md != s, md == s) for s in SRC} \
      | {f"strict_{s}": ((md != s) & tr_s, (md == s) & te_s) for s in SRC}
P, IDX = {}, {}
for k, (tr, te) in tqdm(conds.items(), desc="train-only vocabulary"):
    v = TfidfVectorizer(**VEC).fit(df.model_output[tr])
    Xtr, Xte = v.transform(df.model_output[tr]), v.transform(df.model_output[te])
    P[k] = {t: LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)
            .fit(Xtr, df[t].to_numpy()[tr]).predict_proba(Xte)[:, 1] for t in T}
    IDX[k] = np.where(te)[0]
vr = {}
for k, ix in IDX.items():
    v = vid[ix]; o = np.argsort(v, kind="stable"); u, st = np.unique(v[o], return_index=True); vr[k] = dict(zip(u, np.split(o, st[1:])))


def stats(rows):
    A = {}
    for k in P:
        y = {t: df[t].to_numpy()[IDX[k]][rows[k]] for t in T}
        A[k] = {t: roc_auc_score(y[t], P[k][t][rows[k]]) if len(np.unique(y[t])) == 2 else np.nan for t in T}
    ax = lambda v: {"fabrication": np.mean([v[t] for t in FAB]), "omission": v["H3"],
                    "distortion": np.mean([v[t] for t in DIS]), "ANY": v["any_hallucination"]}
    o = {f"standard|{k}": x for k, x in ax(A["standard"]).items()}
    for fam in ["loso", "strict"]:
        m = ax({t: np.mean([A[f"{fam}_{s}"][t] for s in SRC]) for t in T})
        d = {k: m[k] - o[f"standard|{k}"] for k in m}
        for k in m:
            o[f"{fam}|{k}"] = m[k]; o[f"{fam}|drop_{k}"] = d[k]
        w = min(d["omission"], d["distortion"]); o[f"{fam}|ratio"] = d["fabrication"] / w if w < 0 else np.nan
    return o


pt = stats({k: np.arange(len(ix)) for k, ix in IDX.items()})
videos = np.unique(vid); rng = np.random.default_rng(42); rec = []
for _ in tqdm(range(a.n_boot), desc="bootstrap"):
    d = rng.choice(videos, len(videos)); rec.append(stats({k: np.concatenate([vr[k][v] for v in d if v in vr[k]]) for k in IDX}))
bs = pd.DataFrame(rec)
res = pd.DataFrame([{"condition": k.split("|")[0], "quantity": k.split("|")[1], "point": v,
                     "ci_low": bs[k].quantile(.025), "ci_high": bs[k].quantile(.975)} for k, v in pt.items()])
res.to_csv(OUT / "trainvocab_all_splits.csv", index=False); print(res.round(3).to_string(index=False))
