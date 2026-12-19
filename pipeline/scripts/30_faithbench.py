#!/usr/bin/env python3
"""
Step 30 - the held-out-source test on FaithBench (Bao et al., NAACL 2025). CPU, about 2 minutes.

FaithBench: 800 summaries, 10 LLMs x the same 80 source documents, expert labels.
Label: 1 if the worst annotator label is "Unwanted", else 0.

Splits (all source-document-disjoint, 5 document folds, seed 0):
  standard  every LLM in training and test
  strict    one LLM held out of training AND its test documents unseen (10 LLMs x 5 folds)
Detectors as in step 29: base rate, tfidf, tfidf +bal, ref only, tfidf +ref, tfidf +ref +bal.
Also: accuracy of a classifier naming which of the 10 LLMs wrote a summary.
AUC on pooled out-of-fold predictions; 95% intervals from 1,000 resamples of the 80 documents.

    python3 30_faithbench.py --faithbench FaithBench/FaithBench.csv --out results/faithbench
"""
import argparse, re
from pathlib import Path
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from tqdm.auto import tqdm

ap = argparse.ArgumentParser()
ap.add_argument("--faithbench", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--n-boot", type=int, default=1000)
a = ap.parse_args(); OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)

fb = pd.read_csv(a.faithbench)
y = (fb["worst-label"] == "Unwanted").astype(int).to_numpy()
src = fb.source.astype("category").cat.codes.to_numpy(); llm = fb.LLM.to_numpy()
print(f"{len(fb)} summaries, {fb.LLM.nunique()} LLMs, {fb.source.nunique()} documents, {y.mean():.3f} hallucinated")

STOP = set("a an the and or but if of to in on at by for with from as is are was were be been this that it its".split())
tok = lambda s: {w for w in re.findall(r"[a-z]+", str(s).lower()) if w not in STOP and len(w) > 2}
rt, gt = [tok(x) for x in fb.summary], [tok(x) for x in fb.source]
G0 = np.array([[len(r - q) / max(len(r), 1), len(q - r) / max(len(q), 1), len(r & q) / max(len(r | q), 1),
                len(r & q) / max(len(q), 1), len(r) / max(len(q), 1), np.log1p(len(r - q)), np.log1p(len(q - r))]
               for r, q in zip(rt, gt)])

def balanced_weights(yy, s):
    w = np.empty(len(yy))
    for v in np.unique(s):
        m = s == v; p = min(max(yy[m].mean(), 1e-3), 1 - 1e-3)
        w[m & (yy == 1)] = .5 / p; w[m & (yy == 0)] = .5 / (1 - p)
    return w / w.mean()

VEC = dict(ngram_range=(1, 2), min_df=3, sublinear_tf=True, strip_accents="unicode")
DET = ["base rate", "tfidf", "tfidf +bal", "ref only", "tfidf +ref", "tfidf +ref +bal"]

def fit_predict(tr, te):
    v = TfidfVectorizer(**VEC).fit(fb.summary[tr])
    Xa, Xb = v.transform(fb.summary[tr]), v.transform(fb.summary[te])
    Ra, Rb = v.transform(fb.source[tr]), v.transform(fb.source[te])
    cos = lambda A, B: np.asarray(A.multiply(B).sum(1)).ravel() / (np.sqrt(np.asarray(A.multiply(A).sum(1)).ravel() * np.asarray(B.multiply(B).sum(1)).ravel()) + 1e-9)
    Ga, Gb = np.column_stack([G0[tr], cos(Xa, Ra)]), np.column_stack([G0[te], cos(Xb, Rb)])
    sc = StandardScaler().fit(Ga); Ga, Gb = sc.transform(Ga), sc.transform(Gb)
    XGa, XGb = sparse.hstack([Xa, sparse.csr_matrix(Ga)]).tocsr(), sparse.hstack([Xb, sparse.csr_matrix(Gb)]).tocsr()
    ya = y[tr]; w = balanced_weights(ya, llm[tr])
    B = lambda: LogisticRegression(max_iter=3000, class_weight="balanced")
    U = lambda: LogisticRegression(max_iter=3000)
    base = pd.Series(llm[te]).map(pd.Series(ya).groupby(llm[tr]).mean()).fillna(ya.mean()).to_numpy()
    return {"base rate": base,
            "tfidf": B().fit(Xa, ya).predict_proba(Xb)[:, 1],
            "tfidf +bal": U().fit(Xa, ya, sample_weight=w).predict_proba(Xb)[:, 1],
            "ref only": B().fit(Ga, ya).predict_proba(Gb)[:, 1],
            "tfidf +ref": B().fit(XGa, ya).predict_proba(XGb)[:, 1],
            "tfidf +ref +bal": U().fit(XGa, ya, sample_weight=w).predict_proba(XGb)[:, 1]}

fold = np.random.default_rng(0).permutation(np.arange(src.max() + 1) % 5)[src]
splits = {"standard": [(fold != k, fold == k) for k in range(5)],
          "strict": [((llm != m) & (fold != k), (llm == m) & (fold == k)) for m in np.unique(llm) for k in range(5)]}
P = {}
for name, fl in splits.items():
    P[name] = {d: np.full(len(y), np.nan) for d in DET}
    for tr, te in tqdm(fl, desc=name):
        for d, p in fit_predict(tr, te).items(): P[name][d][te] = p

acc = []
for tr, te in splits["standard"]:
    v = TfidfVectorizer(**VEC).fit(fb.summary[tr])
    m = LogisticRegression(max_iter=3000).fit(v.transform(fb.summary[tr]), llm[tr])
    acc.append((m.predict(v.transform(fb.summary[te])) == llm[te]).mean())
print(f"which-LLM accuracy: {np.mean(acc):.3f} (chance {1 / fb.LLM.nunique():.3f})")

def stats(ix):
    r = {}
    for d in DET:
        r[f"{d}|standard"] = roc_auc_score(y[ix], P["standard"][d][ix])
        r[f"{d}|strict"] = roc_auc_score(y[ix], P["strict"][d][ix])
        r[f"{d}|drop"] = r[f"{d}|strict"] - r[f"{d}|standard"]
    r["base-rate fraction|standard"] = (r["base rate|standard"] - .5) / (r["tfidf|standard"] - .5)
    return r

pt = stats(np.arange(len(y)))
groups = [np.where(src == s)[0] for s in range(src.max() + 1)]
rng = np.random.default_rng(42); bs = []
for _ in tqdm(range(a.n_boot), desc="bootstrap over documents"):
    d = rng.integers(0, len(groups), len(groups)); bs.append(stats(np.concatenate([groups[i] for i in d])))
bs = pd.DataFrame(bs)
res = pd.DataFrame([{"detector": k.split("|")[0], "quantity": k.split("|")[1], "point": v,
                     "ci_low": bs[k].quantile(.025), "ci_high": bs[k].quantile(.975)} for k, v in pt.items()])
res = pd.concat([res, pd.DataFrame([{"detector": "which-LLM classifier", "quantity": "accuracy", "point": np.mean(acc)}])])
res.to_csv(OUT / "faithbench_all.csv", index=False)
print(res.round(3).to_string(index=False))
