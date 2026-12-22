#!/usr/bin/env python3
"""
Step 34 - losses on a fixed test set (CPU, about 25 minutes).

The paper's loss compares a standard AUC pooled over three generators with a
held-out AUC computed within one generator. Pooling credits a detector for
differences in hallucination rate between generators, so part of that loss
is test composition, not transfer. This step removes the difference: for
each generator s, three models are scored on the SAME reports (generator s,
standard test videos):

  all        trained on all three generators' training videos (generator seen)
  matched    as "all", subsampled to the size of the leave-one-out training set
  loo        trained on the other two generators' training videos (strict split)

loss = AUC(all) - AUC(loo) on identical test reports, averaged over the three
folds. Also reported: the pooled standard AUC of the "all" model, and the
composition share = pooled AUC - within-generator AUC of the same model.

Detectors, features, vocabulary (training text only), class weights and the
video-clustered bootstrap (1,000 resamples, seed 42) are those of step 29.

    python3 34_fixed_test.py --labels ../../results/benchmark_labels.csv.gz \
        --out ../../results/rebuttal/fixed_test

In Colab, point --out at a Google Drive folder so the results are kept.
Outputs: fixed_test_all.csv (every quantity with its interval),
fixed_test_summary.csv (one row per detector), fixed_test_perfold.csv.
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
a = ap.parse_args(); OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(a.labels); df["model_output"] = df.model_output.fillna(""); df["ground_truth"] = df.ground_truth.fillna("")
md, vid = df.model.to_numpy(), df.video.to_numpy()
tr_s, te_s = (df.split_random == "train").to_numpy(), (df.split_random == "test").to_numpy()
Y = {t: df[t].to_numpy() for t in T}

# training sets: all generators; leave-one-out per fold; size-matched subsample of all per fold
rng0 = np.random.default_rng(42); TRAIN = {"all": tr_s}
for s in SRC:
    loo = (md != s) & tr_s; TRAIN[f"loo_{s}"] = loo
    pick = rng0.choice(np.where(tr_s)[0], int(loo.sum()), replace=False)
    m = np.zeros(len(df), bool); m[pick] = True; TRAIN[f"matched_{s}"] = m
TEST = np.where(te_s)[0]                      # every model scores all standard test reports once
print({k: int(v.sum()) for k, v in TRAIN.items()}, "test reports:", len(TEST))

rt, gt = [tok(x) for x in df.model_output], [tok(x) for x in df.ground_truth]
G = np.array([[len(r - q) / max(len(r), 1), len(q - r) / max(len(q), 1), len(r & q) / max(len(r | q), 1),
               len(r & q) / max(len(q), 1), len(r) / max(len(q), 1), np.log1p(len(r - q)), np.log1p(len(q - r))]
              for r, q in zip(rt, gt)])

def balanced_weights(y, src):
    w = np.empty(len(y), float)
    for s in np.unique(src):
        m = src == s; p = min(max(y[m].mean(), 1e-3), 1 - 1e-3)
        w[m & (y == 1)] = 0.5 / p; w[m & (y == 0)] = 0.5 / (1 - p)
    return w / w.mean()

DET = ["tfidf", "tfidf_balanced", "grounded", "tfidf+grounded", "tfidf+grounded_bal"]
P = {d: {} for d in DET}                      # P[detector][training set][target] -> scores on TEST
cos = lambda A, B: np.asarray(A.multiply(B).sum(1)).ravel() / (np.sqrt(np.asarray(A.multiply(A).sum(1)).ravel() * np.asarray(B.multiply(B).sum(1)).ravel()) + 1e-9)
for k, tr in tqdm(TRAIN.items(), desc="training sets"):
    v = TfidfVectorizer(**VEC).fit(df.model_output[tr])
    Xa, Xb = v.transform(df.model_output[tr]), v.transform(df.model_output.iloc[TEST])
    Ra, Rb = v.transform(df.ground_truth[tr]), v.transform(df.ground_truth.iloc[TEST])
    Ga, Gb = np.column_stack([G[tr], cos(Xa, Ra)]), np.column_stack([G[TEST], cos(Xb, Rb)])
    sc = StandardScaler().fit(Ga); Ga, Gb = sc.transform(Ga), sc.transform(Gb)
    XGa, XGb = sparse.hstack([Xa, sparse.csr_matrix(Ga)]).tocsr(), sparse.hstack([Xb, sparse.csr_matrix(Gb)]).tocsr()
    for t in tqdm(T, desc=k, leave=False):
        y = Y[t][tr]; bw = balanced_weights(y, md[tr])
        LRb = lambda: LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)
        LRw = lambda: LogisticRegression(max_iter=2000, random_state=42)
        P["tfidf"].setdefault(k, {})[t] = LRb().fit(Xa, y).predict_proba(Xb)[:, 1]
        P["tfidf_balanced"].setdefault(k, {})[t] = LRw().fit(Xa, y, sample_weight=bw).predict_proba(Xb)[:, 1]
        P["grounded"].setdefault(k, {})[t] = LRb().fit(Ga, y).predict_proba(Gb)[:, 1]
        P["tfidf+grounded"].setdefault(k, {})[t] = LRb().fit(XGa, y).predict_proba(XGb)[:, 1]
        P["tfidf+grounded_bal"].setdefault(k, {})[t] = LRw().fit(XGa, y, sample_weight=bw).predict_proba(XGb)[:, 1]

yT = {t: Y[t][TEST] for t in T}; mT, vT = md[TEST], vid[TEST]
def auc(y, p):
    return roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan
def axes(v):
    return {"fabrication": np.mean([v[t] for t in FAB]), "omission": v["H3"],
            "distortion": np.mean([v[t] for t in DIS]), "ANY": v["any_hallucination"]}

def stats(rows, perfold=None):
    out = {}; fold = {s: rows[mT[rows] == s] for s in SRC}
    for d in DET:
        pooled = axes({t: auc(yT[t][rows], P[d]["all"][t][rows]) for t in T})
        A = {m: axes({t: np.mean([auc(yT[t][fold[s]], P[d][m if m == "all" else f"{m}_{s}"][t][fold[s]]) for s in SRC]) for t in T})
             for m in ["all", "matched", "loo"]}
        if perfold is not None:
            for s in SRC:
                for m in ["all", "matched", "loo"]:
                    for t in T:
                        perfold.append({"detector": d, "generator": s, "model": m, "target": t, "n": len(fold[s]),
                                        "prevalence": yT[t][fold[s]].mean(),
                                        "auc": auc(yT[t][fold[s]], P[d][m if m == "all" else f"{m}_{s}"][t][fold[s]])})
        for q in pooled:
            out[f"{d}|pooled_standard_{q}"] = pooled[q]
            out[f"{d}|seen_{q}"] = A["all"][q]; out[f"{d}|seen_matched_{q}"] = A["matched"][q]; out[f"{d}|unseen_{q}"] = A["loo"][q]
            out[f"{d}|composition_{q}"] = pooled[q] - A["all"][q]
            out[f"{d}|loss_{q}"] = A["all"][q] - A["loo"][q]
            out[f"{d}|loss_matched_{q}"] = A["matched"][q] - A["loo"][q]
            out[f"{d}|loss_pooled_{q}"] = pooled[q] - A["loo"][q]
        for tag in ["loss", "loss_matched", "loss_pooled"]:
            w = max(out[f"{d}|{tag}_omission"], out[f"{d}|{tag}_distortion"])
            out[f"{d}|ratio_{tag}"] = out[f"{d}|{tag}_fabrication"] / w if w > 0 else np.nan
    return out

pf = []; pt = stats(np.arange(len(TEST)), pf)
pd.DataFrame(pf).to_csv(OUT / "fixed_test_perfold.csv", index=False)
o = np.argsort(vT, kind="stable"); u, st = np.unique(vT[o], return_index=True); vr = dict(zip(u, np.split(o, st[1:])))
rng = np.random.default_rng(42); rec = []
for _ in tqdm(range(a.n_boot), desc="bootstrap over videos"):
    rec.append(stats(np.concatenate([vr[v] for v in rng.choice(u, len(u))])))
bs = pd.DataFrame(rec)
res = pd.DataFrame([{"detector": k.split("|")[0], "quantity": k.split("|")[1], "point": v,
                     "ci_low": bs[k].quantile(.025), "ci_high": bs[k].quantile(.975)} for k, v in pt.items()])
res.to_csv(OUT / "fixed_test_all.csv", index=False)
wide = res.pivot(index="detector", columns="quantity", values="point").reindex(DET)
cols = ["pooled_standard_fabrication", "seen_fabrication", "unseen_fabrication", "loss_fabrication", "loss_omission",
        "loss_distortion", "ratio_loss", "ratio_loss_matched", "ratio_loss_pooled", "pooled_standard_ANY", "seen_ANY", "unseen_ANY"]
wide[cols].to_csv(OUT / "fixed_test_summary.csv")
pd.set_option("display.width", 250)
print(wide[cols].round(3).to_string())
print(res[res.quantity.isin(["loss_fabrication", "loss_omission", "loss_distortion", "ratio_loss", "ratio_loss_matched", "loss_ANY", "composition_fabrication"])
          & res.detector.isin(["tfidf", "tfidf+grounded", "tfidf+grounded_bal"])].round(3).to_string(index=False))
print(f"\nSaved fixed_test_all.csv, fixed_test_summary.csv and fixed_test_perfold.csv in {OUT}")
