#!/usr/bin/env python3
"""
Step 26 - strict (source- and video-disjoint) split for the remaining linear
detectors: surface, surface-noid and grounded (TF-IDF is in step 14).

Features are built exactly as in steps 01 and 02. Source-identity indicators
are dropped on every held-out split, where they are constant in training and
unseen at test. Same logistic regression as the paper (balanced, seed 42).

For each feature set: standard, leave-one-source-out (LOSO) and strict AUC
per type, fold-mean drops by axis, the fabrication ratio, and a paired
video-clustered bootstrap (one draw of videos shared by every condition).

    python3 26_strict_linear.py --labels ../../results/benchmark_labels.csv.gz \
        --out ../../results/rebuttal/strict_linear --n-boot 1000

Embed is not included: its features are OpenAI embeddings that are not part of
the released corpus.
"""
import argparse, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm.auto import tqdm
from config import HEDGE_RE, TRUNCATION_CAP, MULTI_TURN, content_tokens

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--labels", default="../../results/benchmark_labels.csv.gz")
ap.add_argument("--out", default="../../results/rebuttal/strict_linear")
ap.add_argument("--n-boot", type=int, default=1000)
args = ap.parse_args(); OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=True)

H = ["H1", "H2", "H3", "H4", "H5", "H6"]
AX = {"fabrication": ["H1", "H5", "H6"], "omission": ["H3"], "distortion": ["H2", "H4"]}
df = pd.read_csv(args.labels)
SRC = sorted(df.model.unique()); md = df.model.to_numpy(); vid = df.video.to_numpy()

# ---------------------------------------------------------------- features (as steps 01, 02)
txt = df.model_output
w = txt.str.split().str.len().clip(lower=1); s = txt.str.count(r"[.!?]").clip(lower=1)
surf = pd.DataFrame({
    "n_words": w, "log_words": np.log1p(w), "n_sents": s, "mean_sent_len": w / s,
    "hedge_rate": txt.str.count(HEDGE_RE) / w,
    "detail_rate": txt.str.count(r"\b(\d+|\d{1,2}:\d{2})\b") / w,
    "type_token": txt.str.lower().apply(lambda x: len(set(x.split())) / max(len(x.split()), 1)),
    "truncated": (df.model_output_full_len > TRUNCATION_CAP).astype(int),
    "gt_words": df.ground_truth.str.split().str.len()}).to_numpy(float)
id_gen = pd.get_dummies(df.model, prefix="gen").astype(float).to_numpy()
id_tec = pd.get_dummies(df.technique, prefix="tec").astype(float)
id_tec["multi_turn"] = df.technique.isin(MULTI_TURN).astype(float); id_tec = id_tec.to_numpy()

print("grounded features ...", flush=True)
rt = [set(content_tokens(x)) for x in tqdm(df.model_output, desc="report tokens")]
gt = [set(content_tokens(x)) for x in tqdm(df.ground_truth, desc="reference tokens")]
G = pd.DataFrame([{"novel_rate": len(r - q) / max(len(r), 1), "missing_rate": len(q - r) / max(len(q), 1),
                   "jaccard": len(r & q) / max(len(r | q), 1), "ref_coverage": len(r & q) / max(len(q), 1),
                   "len_ratio": len(r) / max(len(q), 1), "log_novel": np.log1p(len(r - q)),
                   "log_missing": np.log1p(len(q - r))} for r, q in zip(rt, gt)])
tf = TfidfVectorizer(max_features=30000, min_df=3, sublinear_tf=True, strip_accents="unicode", stop_words="english")
tf.fit(pd.concat([df.model_output, df.ground_truth.drop_duplicates()]))
A, B = tf.transform(df.model_output), tf.transform(df.ground_truth)
num = np.asarray(A.multiply(B).sum(axis=1)).ravel()
den = np.sqrt(np.asarray(A.multiply(A).sum(axis=1)).ravel() * np.asarray(B.multiply(B).sum(axis=1)).ravel()) + 1e-9
G["tfidf_cos"] = num / den; G = G.to_numpy(float)


def feats(fs, held_out):
    if fs == "grounded":
        return G
    if fs == "surface_noid":          # no source or strategy indicators
        return surf
    parts = [surf, id_tec]            # surface: strategy indicators always,
    if not held_out:                  # source indicators only where both sides have them
        parts.append(id_gen)
    return np.hstack(parts)


std_tr = (df.split_random == "train").to_numpy(); std_te = (df.split_random == "test").to_numpy()
conds = {"standard": (std_tr, std_te, False)}
for s_ in SRC:
    conds[f"loso_{s_}"] = (md != s_, md == s_, True)
    conds[f"strict_{s_}"] = ((md != s_) & std_tr, (md == s_) & std_te, True)

FS = ["surface", "surface_noid", "grounded"]
P, IDX, rows = {}, {}, []
for fs in FS:
    for name, (a, b, held) in tqdm(conds.items(), desc=f"{fs}", unit="cond"):
        X = feats(fs, held); sc = StandardScaler().fit(X[a]); Xa, Xb = sc.transform(X[a]), sc.transform(X[b])
        P[(fs, name)] = {}
        for t in H:
            y = df[t].to_numpy()
            p = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42).fit(Xa, y[a]).predict_proba(Xb)[:, 1]
            P[(fs, name)][t] = p
            rows.append({"features": fs, "condition": name, "target": t, "auc": roc_auc_score(y[b], p),
                         "n_test": int(b.sum()), "n_train": int(a.sum()), "prevalence_test": float(y[b].mean())})
        IDX[(fs, name)] = np.where(b)[0]
pt = pd.DataFrame(rows); pt.to_csv(OUT / "strict_linear_auc.csv", index=False)


def axes(v):
    return {k: np.mean([v[t] for t in ts]) for k, ts in AX.items()}


def drops(std, fold):
    s_, f_ = axes(std), axes(fold); d = {k: f_[k] - s_[k] for k in s_}
    worst = min(d["omission"], d["distortion"]); d["ratio"] = d["fabrication"] / worst if worst < 0 else np.nan
    return d


def summary(get):
    out = {}
    for fs in FS:
        std = get(fs, "standard")
        for fam in ["loso", "strict"]:
            folds = [get(fs, f"{fam}_{s_}") for s_ in SRC]
            mean = {t: np.nanmean([f[t] for f in folds]) for t in H}
            for k, v in drops(std, mean).items():
                out[f"{fs}|{fam}|{k}"] = v
            for s_, f in zip(SRC, folds):
                out[f"{fs}|{fam}_{s_}|ratio"] = drops(std, f)["ratio"]
    return out


lab = {t: df[t].to_numpy() for t in H}


def auc_rows(fs, name, rows_=None):
    ix = IDX[(fs, name)]; sel = np.arange(len(ix)) if rows_ is None else rows_
    o = {}
    for t in H:
        y = lab[t][ix][sel]
        o[t] = roc_auc_score(y, P[(fs, name)][t][sel]) if len(np.unique(y)) == 2 else np.nan
    return o


point = summary(lambda fs, n: auc_rows(fs, n))
vr = {}
for key, ix in IDX.items():
    v = vid[ix]; order = np.argsort(v, kind="stable"); uv, st = np.unique(v[order], return_index=True)
    vr[key] = dict(zip(uv, np.split(order, st[1:])))
videos = np.array(sorted(df.video.unique())); rng = np.random.default_rng(42); rec = []
for _ in tqdm(range(args.n_boot), desc="paired video bootstrap", unit="resample"):
    draw = rng.choice(videos, len(videos), replace=True)
    cache = {}
    def g(fs, n):
        if (fs, n) not in cache:
            m = vr[(fs, n)]; parts = [m[v] for v in draw if v in m]
            cache[(fs, n)] = auc_rows(fs, n, np.concatenate(parts))
        return cache[(fs, n)]
    rec.append(summary(g))
bs = pd.DataFrame(rec)
res = pd.DataFrame([{"features": k.split("|")[0], "condition": k.split("|")[1], "quantity": k.split("|")[2],
                     "point": v, "ci_low": bs[k].quantile(.025), "ci_high": bs[k].quantile(.975)} for k, v in point.items()])
res.to_csv(OUT / "strict_linear_summary.csv", index=False)
print(res[res.quantity.isin(["fabrication", "omission", "distortion", "ratio"]) &
          res.condition.isin(["loso", "strict"])].round(3).to_string(index=False))
