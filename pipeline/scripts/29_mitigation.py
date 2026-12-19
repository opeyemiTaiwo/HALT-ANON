#!/usr/bin/env python3
"""
Step 29 - what reduces the source shortcut? (CPU, about 15 minutes)

Same protocol as step 28: TF-IDF vocabulary fitted on training text only,
standard video-disjoint split vs leave-one-source-out (LOSO), logistic
regression. Five detectors:

  tfidf                  baseline (class weights balanced overall)
  tfidf_balanced         each training source reweighted to equal label
                         prevalence (positives 0.5/p_s, negatives 0.5/(1-p_s)),
                         so the source's base rate carries no signal in training
  grounded               report-vs-reference features only (step 02's set)
  tfidf+grounded         lexical content plus the reference comparison
  tfidf+grounded_bal     the same, prevalence-balanced

For each: axis AUC on the standard split and under LOSO (mean of 3 folds),
the drop, the fabrication asymmetry ratio, binary AUC; video-clustered 95%
intervals (1,000 resamples, one shared draw) for the drops and the ratio.

    python3 29_mitigation.py --labels ../../results/benchmark_labels.csv.gz --out rebuttal/mitigation
    python3 29_mitigation.py --labels ../../results/benchmark_labels.csv.gz --out rebuttal/mitigation_strict --strict
"""
import argparse, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from tqdm.auto import tqdm

STOP = set("""a an the and or but if while of to in on at by for with from as is are was were be been being this that
these those it its into than then there their they them he she his her we our you your not no do does did done
have has had can could would should may might will shall also such which who whom what when where why how all any
each other some more most very just only over under again further once here both few same so too own off out up down""".split())
tok = lambda s: {w for w in re.findall(r"[a-z]+", str(s).lower()) if w not in STOP and len(w) > 2}

H = ["H1", "H2", "H3", "H4", "H5", "H6"]; T = H + ["any_hallucination"]
FAB, DIS = ["H1", "H5", "H6"], ["H2", "H4"]; SRC = ["Claude", "GPT", "Gemini"]
VEC = dict(max_features=20000, ngram_range=(1, 2), min_df=5, sublinear_tf=True, strip_accents="unicode")
ap = argparse.ArgumentParser()
ap.add_argument("--labels", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--n-boot", type=int, default=1000)
ap.add_argument("--strict", action="store_true", help="also hold out the test videos: train on the held-in sources' training videos, test on the held-out source's test videos")
a = ap.parse_args(); OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(a.labels); df["model_output"] = df.model_output.fillna(""); df["ground_truth"] = df.ground_truth.fillna("")
md, vid = df.model.to_numpy(), df.video.to_numpy()
tr_s, te_s = (df.split_random == "train").to_numpy(), (df.split_random == "test").to_numpy()
conds = {"standard": (tr_s, te_s)} | ({f"loso_{s}": ((md != s) & tr_s, (md == s) & te_s) for s in SRC} if a.strict
                                   else {f"loso_{s}": (md != s, md == s) for s in SRC})

# reference-comparison features (as step 02), plus a TF-IDF cosine fitted on training text per condition below
rt, gt = [tok(x) for x in df.model_output], [tok(x) for x in df.ground_truth]
G = np.array([[len(r - q) / max(len(r), 1), len(q - r) / max(len(q), 1), len(r & q) / max(len(r | q), 1),
               len(r & q) / max(len(q), 1), len(r) / max(len(q), 1), np.log1p(len(r - q)), np.log1p(len(q - r))]
              for r, q in zip(rt, gt)])

def balanced_weights(y, src):
    w = np.empty(len(y), float)
    for s in np.unique(src):
        m = src == s; p = y[m].mean()
        p = min(max(p, 1e-3), 1 - 1e-3)
        w[m & (y == 1)] = 0.5 / p; w[m & (y == 0)] = 0.5 / (1 - p)
    return w / w.mean()

DET = ["tfidf", "tfidf_balanced", "grounded", "tfidf+grounded", "tfidf+grounded_bal"]
P, IDX = {d: {} for d in DET}, {}
for k, (tr, te) in tqdm(conds.items(), desc="conditions"):
    IDX[k] = np.where(te)[0]
    v = TfidfVectorizer(**VEC).fit(df.model_output[tr])
    Xa, Xb = v.transform(df.model_output[tr]), v.transform(df.model_output[te])
    Ra, Rb = v.transform(df.ground_truth[tr]), v.transform(df.ground_truth[te])
    cos = lambda A, B: np.asarray(A.multiply(B).sum(1)).ravel() / (np.sqrt(np.asarray(A.multiply(A).sum(1)).ravel() * np.asarray(B.multiply(B).sum(1)).ravel()) + 1e-9)
    Ga, Gb = np.column_stack([G[tr], cos(Xa, Ra)]), np.column_stack([G[te], cos(Xb, Rb)])
    sc = StandardScaler().fit(Ga); Ga, Gb = sc.transform(Ga), sc.transform(Gb)
    XGa, XGb = sparse.hstack([Xa, sparse.csr_matrix(Ga)]).tocsr(), sparse.hstack([Xb, sparse.csr_matrix(Gb)]).tocsr()
    for t in tqdm(T, desc=k, leave=False):
        y = df[t].to_numpy()[tr]; bw = balanced_weights(y, md[tr])
        LRb = lambda: LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)
        LRw = lambda: LogisticRegression(max_iter=2000, random_state=42)
        P["tfidf"].setdefault(k, {})[t] = LRb().fit(Xa, y).predict_proba(Xb)[:, 1]
        P["tfidf_balanced"].setdefault(k, {})[t] = LRw().fit(Xa, y, sample_weight=bw).predict_proba(Xb)[:, 1]
        P["grounded"].setdefault(k, {})[t] = LRb().fit(Ga, y).predict_proba(Gb)[:, 1]
        P["tfidf+grounded"].setdefault(k, {})[t] = LRb().fit(XGa, y).predict_proba(XGb)[:, 1]
        P["tfidf+grounded_bal"].setdefault(k, {})[t] = LRw().fit(XGa, y, sample_weight=bw).predict_proba(XGb)[:, 1]

vr = {}
for k, ix in IDX.items():
    v_ = vid[ix]; o = np.argsort(v_, kind="stable"); u, st = np.unique(v_[o], return_index=True); vr[k] = dict(zip(u, np.split(o, st[1:])))

def stats(rows):
    out = {}
    for d in DET:
        A = {k: {t: roc_auc_score(df[t].to_numpy()[IDX[k]][rows[k]], P[d][k][t][rows[k]]) for t in T} for k in IDX}
        ax = lambda v: {"fabrication": np.mean([v[t] for t in FAB]), "omission": v["H3"],
                        "distortion": np.mean([v[t] for t in DIS]), "ANY": v["any_hallucination"]}
        st = ax(A["standard"]); lo = ax({t: np.mean([A[f"loso_{s}"][t] for s in SRC]) for t in T})
        for q in st:
            out[f"{d}|standard_{q}"] = st[q]; out[f"{d}|loso_{q}"] = lo[q]; out[f"{d}|drop_{q}"] = lo[q] - st[q]
        w = min(out[f"{d}|drop_omission"], out[f"{d}|drop_distortion"])
        out[f"{d}|ratio"] = out[f"{d}|drop_fabrication"] / w if w < 0 else np.nan
    return out

pt = stats({k: np.arange(len(ix)) for k, ix in IDX.items()})
videos = np.unique(vid); rng = np.random.default_rng(42); rec = []
for _ in tqdm(range(a.n_boot), desc="bootstrap over videos"):
    d = rng.choice(videos, len(videos))
    rec.append(stats({k: np.concatenate([vr[k][v] for v in d if v in vr[k]]) for k in IDX}))
bs = pd.DataFrame(rec)
res = pd.DataFrame([{"detector": k.split("|")[0], "quantity": k.split("|")[1], "point": v,
                     "ci_low": bs[k].quantile(.025), "ci_high": bs[k].quantile(.975)} for k, v in pt.items()])
res.to_csv(OUT / "mitigation_all.csv", index=False)
wide = res.pivot(index="detector", columns="quantity", values="point").reindex(DET)
cols = ["standard_fabrication", "loso_fabrication", "drop_fabrication", "drop_omission", "drop_distortion", "ratio", "standard_ANY", "loso_ANY"]
wide[cols].to_csv(OUT / "mitigation_summary.csv")
print(wide[cols].round(3).to_string())
print(res[res.quantity.isin(["ratio", "drop_fabrication"])].round(3).to_string(index=False))
