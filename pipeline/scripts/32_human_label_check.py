#!/usr/bin/env python3
"""
Step 32 - does the mitigation hold against human labels? CPU, about 10 minutes.

Detectors are trained exactly as in step 29 (panel labels, training-only TF-IDF
vocabulary, leave-one-source-out). Each of the 130 human-validated reports is
scored by the fold that held its own source LLM out, so no detector saw its
writer. Those held-out scores are then compared with
  * the human consensus (reports where the two raters agree, per type), and
  * the panel labels on the same reports,
as AUC by error axis (fabrication = mean of H1, H5, H6; omission = H3;
distortion = mean of H2, H4) and for any hallucination (consensus of each
rater's any-label). 95% intervals from 1,000 resamples of the videos.

    python3 32_human_label_check.py --labels ../../results/benchmark_labels.csv.gz \
        --rater-a ../../data/Rater-A-scores-807.xlsx --rater-b ../../data/Rater-B-scores-807.xlsx \
        --out human_check            # add --strict to hold out the videos too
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

H = ["H1", "H2", "H3", "H4", "H5", "H6"]; T = H + ["any_hallucination"]
SRC = ["Claude", "GPT", "Gemini"]; KEY = ["video", "model", "technique"]
AXES = {"fabrication": ["H1", "H5", "H6"], "omission": ["H3"], "distortion": ["H2", "H4"], "ANY": ["any_hallucination"]}
VEC = dict(max_features=20000, ngram_range=(1, 2), min_df=5, sublinear_tf=True, strip_accents="unicode")
DET = ["tfidf", "tfidf_balanced", "grounded", "tfidf+grounded", "tfidf+grounded_bal"]
STOP = set("""a an the and or but if while of to in on at by for with from as is are was were be been being this that
these those it its into than then there their they them he she his her we our you your not no do does did done
have has had can could would should may might will shall also such which who whom what when where why how all any
each other some more most very just only over under again further once here both few same so too own off out up down""".split())
tok = lambda s: {w for w in re.findall(r"[a-z]+", str(s).lower()) if w not in STOP and len(w) > 2}

ap = argparse.ArgumentParser()
for x in ("labels", "rater-a", "rater-b", "out"): ap.add_argument("--" + x, required=True)
ap.add_argument("--n-boot", type=int, default=1000)
ap.add_argument("--strict", action="store_true", help="also drop every video of the 130 human-validated reports from training, so neither the writer nor the video is seen")
a = ap.parse_args(); OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(a.labels); df["model_output"] = df.model_output.fillna(""); df["ground_truth"] = df.ground_truth.fillna("")
ra, rb = pd.read_excel(a.rater_a), pd.read_excel(a.rater_b)
hum = ra[KEY + [f"human_{h}" for h in H]].merge(rb[KEY + [f"human_{h}" for h in H]], on=KEY, suffixes=("_a", "_b"), validate="one_to_one")
for h in H:
    x, y = hum[f"human_{h}_a"], hum[f"human_{h}_b"]
    hum[f"hum_{h}"] = np.where(x.notna() & y.notna() & (x == y), x, np.nan)
anyA = hum[[f"human_{h}_a" for h in H]].max(axis=1); anyB = hum[[f"human_{h}_b" for h in H]].max(axis=1)
hum["hum_any_hallucination"] = np.where(anyA == anyB, anyA, np.nan)
idx = df.reset_index()[["index"] + KEY].merge(hum, on=KEY, how="inner", validate="one_to_one")
assert len(idx) == 130, len(idx)
md = df.model.to_numpy()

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

P = {d: {t: np.full(len(idx), np.nan) for t in T} for d in DET}
for s in tqdm(SRC, desc="held-out source"):
    tr = (md != s) & (~df.video.isin(idx.video).to_numpy() if a.strict else True)
    rows = idx[idx.model == s]; te = rows["index"].to_numpy(); pos = rows.index.to_numpy()
    v = TfidfVectorizer(**VEC).fit(df.model_output[tr])
    Xa, Xb = v.transform(df.model_output[tr]), v.transform(df.model_output.iloc[te])
    Ra, Rb = v.transform(df.ground_truth[tr]), v.transform(df.ground_truth.iloc[te])
    cos = lambda A, B: np.asarray(A.multiply(B).sum(1)).ravel() / (np.sqrt(np.asarray(A.multiply(A).sum(1)).ravel() * np.asarray(B.multiply(B).sum(1)).ravel()) + 1e-9)
    Ga, Gb = np.column_stack([G[tr], cos(Xa, Ra)]), np.column_stack([G[te], cos(Xb, Rb)])
    sc = StandardScaler().fit(Ga); Ga, Gb = sc.transform(Ga), sc.transform(Gb)
    XGa, XGb = sparse.hstack([Xa, sparse.csr_matrix(Ga)]).tocsr(), sparse.hstack([Xb, sparse.csr_matrix(Gb)]).tocsr()
    for t in tqdm(T, desc=s, leave=False):
        y = df[t].to_numpy()[tr]; bw = balanced_weights(y, md[tr])
        LRb = lambda: LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)
        LRw = lambda: LogisticRegression(max_iter=2000, random_state=42)
        P["tfidf"][t][pos] = LRb().fit(Xa, y).predict_proba(Xb)[:, 1]
        P["tfidf_balanced"][t][pos] = LRw().fit(Xa, y, sample_weight=bw).predict_proba(Xb)[:, 1]
        P["grounded"][t][pos] = LRb().fit(Ga, y).predict_proba(Gb)[:, 1]
        P["tfidf+grounded"][t][pos] = LRb().fit(XGa, y).predict_proba(XGb)[:, 1]
        P["tfidf+grounded_bal"][t][pos] = LRw().fit(XGa, y, sample_weight=bw).predict_proba(XGb)[:, 1]

panel = {t: df[t].to_numpy()[idx["index"].to_numpy()] for t in T}
human = {t: idx[f"hum_{t}"].to_numpy() for t in T}

def auc(y, p):
    m = ~np.isnan(y); y, p = y[m], p[m]
    return roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan

def stats(ix):
    r = {}
    for d in DET:
        for name, lab in (("human", human), ("panel", panel)):
            per = {t: auc(lab[t][ix].astype(float), P[d][t][ix]) for t in T}
            for ax, ts in AXES.items():
                r[f"{d}|{name}_{ax}"] = np.nanmean([per[t] for t in ts])
    for name in ("human", "panel"):
        for ax in AXES:  # paired gain of the full fix over TF-IDF, same resample
            r[f"fix_minus_tfidf|{name}_{ax}"] = r[f"tfidf+grounded_bal|{name}_{ax}"] - r[f"tfidf|{name}_{ax}"]
    return r

pt = stats(np.arange(len(idx)))
vids = idx.video.unique(); grp = {v: np.where(idx.video.to_numpy() == v)[0] for v in vids}
rng = np.random.default_rng(42); bs = []
for _ in tqdm(range(a.n_boot), desc="bootstrap over videos"):
    d = rng.choice(vids, len(vids)); bs.append(stats(np.concatenate([grp[v] for v in d])))
bs = pd.DataFrame(bs)
res = pd.DataFrame([{"detector": k.split("|")[0], "quantity": k.split("|")[1], "point": v,
                     "ci_low": bs[k].quantile(.025), "ci_high": bs[k].quantile(.975)} for k, v in pt.items()])
n = {t: int((~np.isnan(human[t])).sum()) for t in T}; pos = {t: int(np.nansum(human[t])) for t in T}
res.to_csv(OUT / "human_check_all.csv", index=False)
pd.DataFrame({"n_agreed": n, "n_positive_human": pos}).to_csv(OUT / "human_check_counts.csv")
print("reports with rater agreement and positives per target:", n, pos)
print(res.pivot(index="detector", columns="quantity", values="point").round(3).to_string())
print(res.round(3).to_string(index=False))
