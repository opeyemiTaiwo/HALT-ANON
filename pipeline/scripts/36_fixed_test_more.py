#!/usr/bin/env python3
"""
Step 36 - losses on a fixed test set for the encoders, RAGTruth and FaithBench. CPU.

Step 34 showed that comparing a standard AUC pooled over generators with a
held-out AUC inside one generator mixes test composition with transfer. This
step applies the same correction to the other analyses: for each generator,
the model that saw it and the model that did not are scored on the SAME
reports, and the loss is seen minus unseen, averaged over generators.

  A  encoders   No training: uses the predictions saved by step 18.
                seen = the standard-split model on generator s's test reports;
                unseen = the strict-split model for s on the same reports.
  B  RAGTruth   Refits TF-IDF as in step 20. seen = the all-generator model on
                generator g's test responses; unseen = leave-g-out on the same.
  C  FaithBench Refits the detectors of step 30. AUC inside each LLM's summaries
                for the standard and the strict predictions, mean of ten LLMs.
  D  judges     The crossed sample of step 19 (or 35), with Qwen's labels and
                with the panel's labels: TF-IDF as in step 23, scored inside
                each generator for the seen and the unseen model.

Each part runs only if its input is given. Intervals: 1,000 resamples of
videos (A), prompts (B) or documents (C), seed 42.

    python3 36_fixed_test_more.py --out rebuttal/fixed_test_more \
        --labels benchmark_labels.csv.gz --pred-dir rebuttal/encoder_preds \
        --ragtruth RAGTruth/dataset --faithbench FaithBench/FaithBench.csv \
        --qwen rebuttal/qwen_crossed_raw.csv --qwen-name judge_capped

Outputs: encoders_fixed.csv, ragtruth_fixed.csv, faithbench_fixed.csv, <qwen-name>_fixed.csv.
"""
import argparse, glob, os, re, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from tqdm.auto import tqdm

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--n-boot", type=int, default=1000)
ap.add_argument("--labels"); ap.add_argument("--pred-dir"); ap.add_argument("--ragtruth"); ap.add_argument("--faithbench")
ap.add_argument("--qwen", help="qwen_crossed_raw.csv (step 19) or qwen_untruncated_raw.csv (step 35)"); ap.add_argument("--qwen-name", default="judge")
a = ap.parse_args(); OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 250)


def auc(y, p):
    return roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan


def table(pt, bs, split):
    return pd.DataFrame([dict(zip(split, k.split("|")), point=v, ci_low=np.nanpercentile(bs[k], 2.5),
                              ci_high=np.nanpercentile(bs[k], 97.5)) for k, v in pt.items()])


# ============================================================ A. encoders, from saved predictions
if a.labels and a.pred_dir:
    H = ["H1", "H2", "H3", "H4", "H5", "H6"]; T = H + ["any_hallucination"]
    FAB, DIS = ["H1", "H5", "H6"], ["H2", "H4"]; SRC = ["Claude", "GPT", "Gemini"]
    df = pd.read_csv(a.labels, usecols=["model", "video", "split_random"] + T)
    te = np.where(df.split_random == "test")[0]; pos = {r: i for i, r in enumerate(te)}
    yT = {t: df[t].to_numpy()[te] for t in T}; mT, vT = df.model.to_numpy()[te], df.video.to_numpy()[te]

    def load(tag, cond, seed):
        f = Path(a.pred_dir) / f"{tag}__{cond}_s{seed}.csv.gz"
        if not f.exists():
            return None
        x = pd.read_csv(f); out = {t: np.full(len(te), np.nan) for t in T}
        ix = x.row.map(pos).to_numpy()
        for t in T:
            out[t][ix] = x[f"p_{t}"].to_numpy()
        return out

    runs = {}   # (tag, seed) -> {"seen": scores on all test reports, "unseen": scores from each generator's strict model}
    for f in sorted(glob.glob(str(Path(a.pred_dir) / "*__random_s*.csv.gz"))):
        tag, seed = re.match(r"(.+)__random_s(\d+)\.csv\.gz", os.path.basename(f)).groups()
        seen = load(tag, "random", seed); parts = [load(tag, f"strict_{s}", seed) for s in SRC]
        if any(p is None for p in parts):
            print(f"skipping {tag} seed {seed}: a strict prediction file is missing"); continue
        un = {t: np.where(mT == SRC[0], parts[0][t], np.where(mT == SRC[1], parts[1][t], parts[2][t])) for t in T}
        assert all(np.isfinite(seen[t]).all() and np.isfinite(un[t]).all() for t in T), f"{tag} s{seed}: predictions do not cover the test reports"
        runs[(tag, seed)] = {"seen": seen, "unseen": un}
    tags = sorted({k[0] for k in runs}); print("encoder runs:", sorted(runs))
    axes = lambda v: {"fabrication": np.mean([v[t] for t in FAB]), "omission": v["H3"], "distortion": np.mean([v[t] for t in DIS]), "ANY": v["any_hallucination"]}

    def one(run, rows):
        fold = {s: rows[mT[rows] == s] for s in SRC}; r = {}
        pooled = axes({t: auc(yT[t][rows], run["seen"][t][rows]) for t in T})
        A = {m: axes({t: np.mean([auc(yT[t][fold[s]], run[m][t][fold[s]]) for s in SRC]) for t in T}) for m in ["seen", "unseen"]}
        for q in pooled:
            r[f"pooled_standard_{q}"] = pooled[q]; r[f"seen_{q}"] = A["seen"][q]; r[f"unseen_{q}"] = A["unseen"][q]
            r[f"loss_{q}"] = A["seen"][q] - A["unseen"][q]; r[f"loss_pooled_{q}"] = pooled[q] - A["unseen"][q]
        for s in SRC:
            for t in ["H1", "H3", "any_hallucination"]:
                r[f"seen_{t}_{s}"] = auc(yT[t][fold[s]], run["seen"][t][fold[s]]); r[f"unseen_{t}_{s}"] = auc(yT[t][fold[s]], run["unseen"][t][fold[s]])
        return r

    def finish(r):
        for tag_ in ["loss", "loss_pooled"]:
            w = max(r[f"{tag_}_omission"], r[f"{tag_}_distortion"])
            r[f"ratio_{tag_}"] = r[f"{tag_}_fabrication"] / w if w > 0 else np.nan
        r["difference_loss"] = r["loss_fabrication"] - np.mean([r["loss_omission"], r["loss_distortion"]])
        return r

    def stats(rows):
        out = {}
        for tag in tags:
            per = {seed: one(runs[(tg, seed)], rows) for (tg, seed) in runs if tg == tag}
            for seed, r in per.items():
                for k, v in finish(dict(r)).items(): out[f"{tag}|seed {seed}|{k}"] = v
            mean = {k: np.mean([per[s][k] for s in per]) for k in next(iter(per.values()))}
            for k, v in finish(mean).items(): out[f"{tag}|mean of {len(per)} seeds|{k}"] = v
        return out

    o = np.argsort(vT, kind="stable"); u, st = np.unique(vT[o], return_index=True); vr = dict(zip(u, np.split(o, st[1:])))
    pt = stats(np.arange(len(te))); rng = np.random.default_rng(42)
    bs = pd.DataFrame([stats(np.concatenate([vr[v] for v in rng.choice(u, len(u))])) for _ in tqdm(range(a.n_boot), desc="A encoders: bootstrap over videos")])
    E = table(pt, bs, ["detector", "seeds", "quantity"]); E.to_csv(OUT / "encoders_fixed.csv", index=False)
    show = ["pooled_standard_fabrication", "seen_fabrication", "unseen_fabrication", "loss_fabrication", "loss_omission", "loss_distortion",
            "ratio_loss", "difference_loss", "ratio_loss_pooled", "seen_ANY", "unseen_ANY"]
    print(E[E.seeds.str.startswith("mean") & E.quantity.isin(show)].round(3).to_string(index=False))

# ============================================================ B. RAGTruth
if a.ragtruth:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    r = pd.read_json(Path(a.ragtruth) / "response.jsonl", lines=True, dtype={"source_id": str, "id": str})
    s = pd.read_json(Path(a.ragtruth) / "source_info.jsonl", lines=True, dtype={"source_id": str})
    df = r.merge(s[["source_id", "task_type"]], on="source_id", how="left", validate="many_to_one")
    types = df.labels.apply(lambda L: {l["label_type"] for l in L})
    df["baseless"] = types.apply(lambda t: int(any("Baseless" in x for x in t)))
    df["conflict"] = types.apply(lambda t: int(any("Conflict" in x for x in t)))
    df["any"] = ((df.baseless + df.conflict) > 0).astype(int); df["response"] = df.response.fillna("")
    T = ["baseless", "conflict", "any"]; GEN = sorted(df.model.unique())
    gm = df.model.to_numpy(); tr_p = (df.split == "train").to_numpy(); te = np.where(~tr_p)[0]
    VEC = dict(max_features=20000, ngram_range=(1, 2), min_df=5, sublinear_tf=True, strip_accents="unicode")

    def fit(tr):
        v = TfidfVectorizer(**VEC).fit(df.response[tr]); Xtr, Xte = v.transform(df.response[tr]), v.transform(df.response.iloc[te])
        return {t: LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42).fit(Xtr, df[t].to_numpy()[tr]).predict_proba(Xte)[:, 1] for t in T}

    P = {"all": fit(tr_p)}
    for g in tqdm(GEN, desc="B RAGTruth: leave-one-generator-out fits"):
        P[g] = fit((gm != g) & tr_p)
    yT = {t: df[t].to_numpy()[te] for t in T}; gT, sT = gm[te], df.source_id.to_numpy()[te]

    def stats(rows):
        out = {}; fold = {g: rows[gT[rows] == g] for g in GEN}
        for t in T:
            pooled = auc(yT[t][rows], P["all"][t][rows])
            seen = np.nanmean([auc(yT[t][fold[g]], P["all"][t][fold[g]]) for g in GEN])
            un = np.nanmean([auc(yT[t][fold[g]], P[g][t][fold[g]]) for g in GEN])
            out[f"{t}|pooled_standard"] = pooled; out[f"{t}|seen"] = seen; out[f"{t}|unseen"] = un
            out[f"{t}|loss"] = seen - un; out[f"{t}|loss_pooled"] = pooled - un; out[f"{t}|composition"] = pooled - seen
        out["baseless minus conflict|loss"] = out["baseless|loss"] - out["conflict|loss"]
        return out

    o = np.argsort(sT, kind="stable"); u, st = np.unique(sT[o], return_index=True); vr = dict(zip(u, np.split(o, st[1:])))
    pt = stats(np.arange(len(te))); rng = np.random.default_rng(42)
    bs = pd.DataFrame([stats(np.concatenate([vr[v] for v in rng.choice(u, len(u))])) for _ in tqdm(range(a.n_boot), desc="B RAGTruth: bootstrap over prompts")])
    R = table(pt, bs, ["target", "quantity"]); R.to_csv(OUT / "ragtruth_fixed.csv", index=False); print(R.round(3).to_string(index=False))

# ============================================================ C. FaithBench
if a.faithbench:
    from scipy import sparse
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    fb = pd.read_csv(a.faithbench); y = (fb["worst-label"] == "Unwanted").astype(int).to_numpy()
    src = fb.source.astype("category").cat.codes.to_numpy(); llm = fb.LLM.to_numpy(); LLMS = np.unique(llm)
    STOP = set("a an the and or but if of to in on at by for with from as is are was were be been this that it its".split())
    tok = lambda s: {w for w in re.findall(r"[a-z]+", str(s).lower()) if w not in STOP and len(w) > 2}
    rt, gt = [tok(x) for x in fb.summary], [tok(x) for x in fb.source]
    G0 = np.array([[len(r - q) / max(len(r), 1), len(q - r) / max(len(q), 1), len(r & q) / max(len(r | q), 1),
                    len(r & q) / max(len(q), 1), len(r) / max(len(q), 1), np.log1p(len(r - q)), np.log1p(len(q - r))] for r, q in zip(rt, gt)])

    def balanced_weights(yy, s):
        w = np.empty(len(yy))
        for v in np.unique(s):
            m = s == v; p = min(max(yy[m].mean(), 1e-3), 1 - 1e-3)
            w[m & (yy == 1)] = .5 / p; w[m & (yy == 0)] = .5 / (1 - p)
        return w / w.mean()

    VEC = dict(ngram_range=(1, 2), min_df=3, sublinear_tf=True, strip_accents="unicode")
    DET = ["tfidf", "tfidf +bal", "ref only", "tfidf +ref", "tfidf +ref +bal"]

    def fit_predict(tr, te):
        v = TfidfVectorizer(**VEC).fit(fb.summary[tr])
        Xa, Xb = v.transform(fb.summary[tr]), v.transform(fb.summary[te]); Ra, Rb = v.transform(fb.source[tr]), v.transform(fb.source[te])
        cos = lambda A, B: np.asarray(A.multiply(B).sum(1)).ravel() / (np.sqrt(np.asarray(A.multiply(A).sum(1)).ravel() * np.asarray(B.multiply(B).sum(1)).ravel()) + 1e-9)
        Ga, Gb = np.column_stack([G0[tr], cos(Xa, Ra)]), np.column_stack([G0[te], cos(Xb, Rb)])
        sc = StandardScaler().fit(Ga); Ga, Gb = sc.transform(Ga), sc.transform(Gb)
        XGa, XGb = sparse.hstack([Xa, sparse.csr_matrix(Ga)]).tocsr(), sparse.hstack([Xb, sparse.csr_matrix(Gb)]).tocsr()
        ya = y[tr]; w = balanced_weights(ya, llm[tr])
        B = lambda: LogisticRegression(max_iter=3000, class_weight="balanced"); U = lambda: LogisticRegression(max_iter=3000)
        return {"tfidf": B().fit(Xa, ya).predict_proba(Xb)[:, 1], "tfidf +bal": U().fit(Xa, ya, sample_weight=w).predict_proba(Xb)[:, 1],
                "ref only": B().fit(Ga, ya).predict_proba(Gb)[:, 1], "tfidf +ref": B().fit(XGa, ya).predict_proba(XGb)[:, 1],
                "tfidf +ref +bal": U().fit(XGa, ya, sample_weight=w).predict_proba(XGb)[:, 1]}

    fold = np.random.default_rng(0).permutation(np.arange(src.max() + 1) % 5)[src]
    splits = {"standard": [(fold != k, fold == k) for k in range(5)],
              "strict": [((llm != m) & (fold != k), (llm == m) & (fold == k)) for m in LLMS for k in range(5)]}
    P = {}
    for name, fl in splits.items():
        P[name] = {d: np.full(len(y), np.nan) for d in DET}
        for tr, te_ in tqdm(fl, desc=f"C FaithBench: {name} fits"):
            for d, p in fit_predict(tr, te_).items(): P[name][d][te_] = p

    def stats(ix):
        out = {}; by = {m: ix[llm[ix] == m] for m in LLMS}
        for d in DET:
            pooled = auc(y[ix], P["standard"][d][ix])
            seen = np.nanmean([auc(y[by[m]], P["standard"][d][by[m]]) for m in LLMS])
            un = np.nanmean([auc(y[by[m]], P["strict"][d][by[m]]) for m in LLMS])
            out[f"{d}|pooled_standard"] = pooled; out[f"{d}|seen"] = seen; out[f"{d}|unseen"] = un; out[f"{d}|loss"] = seen - un
            out[f"{d}|pooled_strict"] = auc(y[ix], P["strict"][d][ix])
        return out

    pt = stats(np.arange(len(y))); groups = [np.where(src == s_)[0] for s_ in range(src.max() + 1)]; rng = np.random.default_rng(42)
    bs = pd.DataFrame([stats(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])) for _ in tqdm(range(a.n_boot), desc="C FaithBench: bootstrap over documents")])
    F = table(pt, bs, ["detector", "quantity"]); F.to_csv(OUT / "faithbench_fixed.csv", index=False); print(F.round(3).to_string(index=False))

# ============================================================ D. one fixed judge (Qwen) and the panel, same reports
if a.labels and a.qwen:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    H = ["H1", "H2", "H3", "H4", "H5", "H6"]; FAB, DIS = ["H1", "H5", "H6"], ["H2", "H4"]; SRC = ["Claude", "GPT", "Gemini"]
    VEC = dict(max_features=20000, ngram_range=(1, 2), min_df=5, sublinear_tf=True, strip_accents="unicode")
    bench = pd.read_csv(a.labels); bench["row"] = np.arange(len(bench)); bench["model_output"] = bench.model_output.fillna("")
    q = pd.read_csv(a.qwen); q = q[q.parsed == 1].drop_duplicates("row")
    c = q[q["sample"] == "crossed"].merge(bench[["row", "model_output"] + H], on="row", how="left", validate="one_to_one").reset_index(drop=True)
    vid, src_ = c.video.to_numpy(), c.model.to_numpy(); folds = list(GroupKFold(n_splits=5).split(c, groups=vid))
    print(f"D: {len(c)} crossed reports, {len(np.unique(vid))} videos")

    def fit_scores(tr, te_, ycols):
        v = TfidfVectorizer(**VEC).fit(c.model_output.iloc[tr]); Xtr, Xte = v.transform(c.model_output.iloc[tr]), v.transform(c.model_output.iloc[te_])
        out = {}
        for h, col in ycols.items():
            yy = c[col].to_numpy().astype(int)
            out[h] = (np.full(len(te_), yy[tr].mean()) if len(np.unique(yy[tr])) < 2 else
                      LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42).fit(Xtr, yy[tr]).predict_proba(Xte)[:, 1])
        return out

    PQ, YQ = {}, {}
    for lab, pre in [("qwen", "qwen_"), ("panel", "")]:
        cols = {h: f"{pre}{h}" for h in H}; YQ[lab] = {h: c[cols[h]].to_numpy().astype(int) for h in H}
        seen, un = {h: np.full(len(c), np.nan) for h in H}, {h: np.full(len(c), np.nan) for h in H}
        for tr, te_ in tqdm(folds, desc=f"D {lab} labels: fits"):
            sc = fit_scores(tr, te_, cols)
            for h in H: seen[h][te_] = sc[h]
            for held in SRC:
                tr2, te2 = tr[src_[tr] != held], te_[src_[te_] == held]; sc = fit_scores(tr2, te2, cols)
                for h in H: un[h][te2] = sc[h]
        PQ[lab] = {"seen": seen, "unseen": un}
    axq = lambda v: {"fabrication": np.nanmean([v[h] for h in FAB]), "omission": v["H3"], "distortion": np.nanmean([v[h] for h in DIS])}

    def stats(rows):
        out = {}; fold = {s_: rows[src_[rows] == s_] for s_ in SRC}
        for lab in PQ:
            pooled = axq({h: auc(YQ[lab][h][rows], PQ[lab]["seen"][h][rows]) for h in H})
            A = {m: axq({h: np.nanmean([auc(YQ[lab][h][fold[s_]], PQ[lab][m][h][fold[s_]]) for s_ in SRC]) for h in H}) for m in ["seen", "unseen"]}
            L = {}
            for k in pooled:
                out[f"{lab}|pooled_standard_{k}"] = pooled[k]; out[f"{lab}|seen_{k}"] = A["seen"][k]; out[f"{lab}|unseen_{k}"] = A["unseen"][k]
                L[k] = A["seen"][k] - A["unseen"][k]; out[f"{lab}|loss_{k}"] = L[k]; out[f"{lab}|loss_pooled_{k}"] = pooled[k] - A["unseen"][k]
            w = max(L["omission"], L["distortion"]); out[f"{lab}|ratio_loss"] = L["fabrication"] / w if w > 0 else np.nan
            out[f"{lab}|difference_loss"] = L["fabrication"] - np.mean([L["omission"], L["distortion"]])
            wp = max(out[f"{lab}|loss_pooled_omission"], out[f"{lab}|loss_pooled_distortion"])
            out[f"{lab}|ratio_loss_pooled"] = out[f"{lab}|loss_pooled_fabrication"] / wp if wp > 0 else np.nan
        return out

    videos = np.unique(vid); vrows = {v: np.where(vid == v)[0] for v in videos}
    pt = stats(np.arange(len(c))); rng = np.random.default_rng(42)
    bs = pd.DataFrame([stats(np.concatenate([vrows[v] for v in rng.choice(videos, len(videos))])) for _ in tqdm(range(a.n_boot), desc="D judges: bootstrap over videos")])
    Q = table(pt, bs, ["labels", "quantity"]); Q.to_csv(OUT / (a.qwen_name + "_fixed.csv"), index=False); print(Q.round(3).to_string(index=False))
print(f"\nSaved in {OUT}")
