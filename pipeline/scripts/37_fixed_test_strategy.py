#!/usr/bin/env python3
"""
Step 37 - fixed-test scoring across the eight prompting strategies (CPU).

Step 34 asks what a detector loses on a generator it has not seen, and how
much of a mixed score comes from scoring three generators together. This
step asks the same two questions about the prompting strategy, with the same
detectors, features, vocabulary (training text only), class weights, split
and video-clustered bootstrap (1,000 resamples, seed 42) as step 34.

Every model scores the same standard test reports once. Training sets:

  all            all eight strategies (strategy seen)
  loo_<s>        the other seven strategies (strategy s unseen)
  matched_<s>    "all", subsampled to the size of loo_<s>
  only_single    the four single-turn strategies only
  only_multi     the four multi-turn strategies only
  matched_single / matched_multi   "all", subsampled to those two sizes

Quantities, per detector and per error category (fabrication = mean of H1,
H5, H6; omission = H3; distortion = mean of H2, H4; ANY):

  mixed                  one AUC over all test reports, model "all"
  within_generator       AUC within each generator, mean of three, "all"
  within_strategy        AUC within each strategy, mean of eight, "all"
  within_cell            AUC within each generator x strategy cell, mean of
                         the cells that contain both classes, "all"
  inflation_generator    mixed - within_generator   (step 34's composition)
  inflation_strategy     mixed - within_strategy
  inflation_strategy_given_generator   within_generator - within_cell
  unseen_strategy        AUC within strategy s for loo_<s>, mean of eight
  loss_strategy          within_strategy - unseen_strategy (same reports)
  loss_strategy_matched  the same with matched_<s> as the seen model
  loss_strategy_cell     the same loss computed within cells
  loss_single_to_multi   on multi-turn reports: "all" minus only_single,
                         within strategy, mean of the four multi-turn ones
  loss_multi_to_single   the reverse, and both with size-matched seen models

Predictions are saved after every training set, so an interrupted run
continues from where it stopped when the same command is run again.

    python3 37_fixed_test_strategy.py --labels ../../results/benchmark_labels.csv.gz \
        --out ../../results/rebuttal/fixed_test_strategy

In Colab, point --out at a Google Drive folder so the results are kept.
Outputs: strategy_fixed_all.csv (every quantity with its interval),
strategy_fixed_summary.csv (one row per detector),
strategy_fixed_perstrategy.csv and strategy_fixed_percell.csv.
"""
import argparse, re
from pathlib import Path
import numpy as np, pandas as pd
from scipy import sparse
from scipy.stats import rankdata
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
ap.add_argument("--smoke", type=int, default=0,
                help="quick check of the code on this many videos; files get the suffix _SMOKE and are not results")
a = ap.parse_args(); OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
TAG = "_SMOKE" if a.smoke else ""; PRED = OUT / f"predictions{TAG}"; PRED.mkdir(exist_ok=True)

df = pd.read_csv(a.labels); df["model_output"] = df.model_output.fillna(""); df["ground_truth"] = df.ground_truth.fillna("")
if a.smoke:
    keep = np.random.default_rng(0).choice(np.sort(df.video.unique()), a.smoke, replace=False)
    df = df[df.video.isin(keep)].reset_index(drop=True)
md, tq, vid = df.model.to_numpy(), df.technique.to_numpy(), df.video.to_numpy()
tr_s, te_s = (df.split_random == "train").to_numpy(), (df.split_random == "test").to_numpy()
Y = {t: df[t].to_numpy() for t in T}

# the corpus's own held-out-strategy split defines the two families: its training side is single-turn
STR = sorted(df.technique.unique())
SINGLE = sorted(df.technique[df.split_heldout_technique == "train"].unique())
MULTI = sorted(df.technique[df.split_heldout_technique == "test"].unique())
assert len(STR) == 8 and len(SINGLE) == 4 and len(MULTI) == 4 and not set(SINGLE) & set(MULTI), (SINGLE, MULTI)
print("single-turn:", SINGLE); print("multi-turn: ", MULTI)

rng0 = np.random.default_rng(42); TRAIN = {"all": tr_s}
def matched(n):
    m = np.zeros(len(df), bool); m[rng0.choice(np.where(tr_s)[0], int(n), replace=False)] = True; return m
for s in STR:
    TRAIN[f"loo_{s}"] = (tq != s) & tr_s; TRAIN[f"matched_{s}"] = matched(TRAIN[f"loo_{s}"].sum())
TRAIN["only_single"] = np.isin(tq, SINGLE) & tr_s; TRAIN["matched_single"] = matched(TRAIN["only_single"].sum())
TRAIN["only_multi"] = np.isin(tq, MULTI) & tr_s; TRAIN["matched_multi"] = matched(TRAIN["only_multi"].sum())
TEST = np.where(te_s)[0]
print({k: int(v.sum()) for k, v in TRAIN.items()}, "test reports:", len(TEST))

rt, gt = [tok(x) for x in df.model_output], [tok(x) for x in df.ground_truth]
G = np.array([[len(r - q) / max(len(r), 1), len(q - r) / max(len(q), 1), len(r & q) / max(len(r | q), 1),
               len(r & q) / max(len(q), 1), len(r) / max(len(q), 1), np.log1p(len(r - q)), np.log1p(len(q - r))]
              for r, q in zip(rt, gt)])

DET = ["tfidf", "grounded", "tfidf+grounded"]
P = {d: {} for d in DET}                      # P[detector][training set][target] -> scores on TEST
cos = lambda A, B: np.asarray(A.multiply(B).sum(1)).ravel() / (np.sqrt(np.asarray(A.multiply(A).sum(1)).ravel() * np.asarray(B.multiply(B).sum(1)).ravel()) + 1e-9)
safe = lambda k: re.sub(r"[^A-Za-z0-9_+-]", "_", k)
for k, tr in tqdm(TRAIN.items(), desc="training sets"):
    f = PRED / f"{safe(k)}.npz"
    if f.exists():                            # resume: this training set was finished in an earlier run
        z = np.load(f)
        if int(z["n_train"]) == int(tr.sum()) and int(z["n_test"]) == len(TEST):
            for d in DET:
                P[d][k] = {t: z[f"{d}|{t}"] for t in T}
            continue
    v = TfidfVectorizer(**VEC).fit(df.model_output[tr])
    Xa, Xb = v.transform(df.model_output[tr]), v.transform(df.model_output.iloc[TEST])
    Ra, Rb = v.transform(df.ground_truth[tr]), v.transform(df.ground_truth.iloc[TEST])
    Ga, Gb = np.column_stack([G[tr], cos(Xa, Ra)]), np.column_stack([G[TEST], cos(Xb, Rb)])
    sc = StandardScaler().fit(Ga); Ga, Gb = sc.transform(Ga), sc.transform(Gb)
    XGa, XGb = sparse.hstack([Xa, sparse.csr_matrix(Ga)]).tocsr(), sparse.hstack([Xb, sparse.csr_matrix(Gb)]).tocsr()
    for d in DET:
        P[d][k] = {}
    for t in tqdm(T, desc=k, leave=False):
        y = Y[t][tr]
        LRb = lambda: LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)
        P["tfidf"][k][t] = LRb().fit(Xa, y).predict_proba(Xb)[:, 1]
        P["grounded"][k][t] = LRb().fit(Ga, y).predict_proba(Gb)[:, 1]
        P["tfidf+grounded"][k][t] = LRb().fit(XGa, y).predict_proba(XGb)[:, 1]
    np.savez(f, n_train=int(tr.sum()), n_test=len(TEST), **{f"{d}|{t}": P[d][k][t] for d in DET for t in T})

yT = {t: Y[t][TEST] for t in T}; mT, sT, vT = md[TEST], tq[TEST], vid[TEST]
def auc(y, p):                                # same value as sklearn's roc_auc_score, ties included; NaN with one class
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    return (rankdata(p)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
chk = [(yT[t], P["tfidf"]["all"][t]) for t in T if 0 < yT[t].sum() < len(TEST)]
assert all(abs(auc(y, p) - roc_auc_score(y, p)) < 1e-12 for y, p in chk), "AUC check failed"

def axes(v):
    return {"fabrication": np.mean([v[t] for t in FAB]), "omission": v["H3"],
            "distortion": np.mean([v[t] for t in DIS]), "ANY": v["any_hallucination"]}
def nanmean(x):
    x = np.asarray(x, float); return np.nan if np.isnan(x).all() else np.nanmean(x)

def stats(rows, per=None, cellrec=None):
    out = {}
    gen = {g: rows[mT[rows] == g] for g in SRC}; stg = {s: rows[sT[rows] == s] for s in STR}
    cell = {(g, s): rows[(mT[rows] == g) & (sT[rows] == s)] for g in SRC for s in STR}
    for d in DET:
        A = lambda k, t, r: auc(yT[t][r], P[d][k][t][r])
        mixed = axes({t: A("all", t, rows) for t in T})
        w_gen = axes({t: np.mean([A("all", t, gen[g]) for g in SRC]) for t in T})
        seen = axes({t: np.mean([A("all", t, stg[s]) for s in STR]) for t in T})
        seen_m = axes({t: np.mean([A(f"matched_{s}", t, stg[s]) for s in STR]) for t in T})
        unseen = axes({t: np.mean([A(f"loo_{s}", t, stg[s]) for s in STR]) for t in T})
        c_seen = axes({t: nanmean([A("all", t, cell[c]) for c in cell]) for t in T})
        c_unseen = axes({t: nanmean([A(f"loo_{c[1]}", t, cell[c]) for c in cell]) for t in T})
        fam = {}
        for name, test_fam, only, mat in [("single_to_multi", MULTI, "only_single", "matched_single"),
                                           ("multi_to_single", SINGLE, "only_multi", "matched_multi")]:
            fam[name] = {m: axes({t: np.mean([A(k, t, stg[s]) for s in test_fam]) for t in T})
                         for m, k in [("seen", "all"), ("matched", mat), ("unseen", only)]}
        if per is not None:
            for s in STR:
                for m, k in [("seen", "all"), ("seen_matched", f"matched_{s}"), ("unseen", f"loo_{s}"),
                             ("unseen_family", "only_single" if s in MULTI else "only_multi")]:
                    for t in T:
                        per.append({"detector": d, "strategy": s, "family": "multi-turn" if s in MULTI else "single-turn",
                                    "model": m, "target": t, "n": len(stg[s]), "prevalence": yT[t][stg[s]].mean(),
                                    "auc": A(k, t, stg[s])})
            for c in cell:
                for m, k in [("seen", "all"), ("unseen", f"loo_{c[1]}")]:
                    for t in T:
                        cellrec.append({"detector": d, "generator": c[0], "strategy": c[1], "model": m, "target": t,
                                        "n": len(cell[c]), "prevalence": yT[t][cell[c]].mean(), "auc": A(k, t, cell[c])})
        for q in mixed:
            o = lambda name, val: out.__setitem__(f"{d}|{name}_{q}", val)
            o("mixed", mixed[q]); o("within_generator", w_gen[q]); o("within_strategy", seen[q]); o("within_cell", c_seen[q])
            o("inflation_generator", mixed[q] - w_gen[q]); o("inflation_strategy", mixed[q] - seen[q])
            o("inflation_strategy_given_generator", w_gen[q] - c_seen[q])
            o("unseen_strategy", unseen[q]); o("loss_strategy", seen[q] - unseen[q])
            o("loss_strategy_matched", seen_m[q] - unseen[q])
            o("unseen_strategy_cell", c_unseen[q]); o("loss_strategy_cell", c_seen[q] - c_unseen[q])
            for name in fam:
                o(f"seen_{name}", fam[name]["seen"][q]); o(f"unseen_{name}", fam[name]["unseen"][q])
                o(f"loss_{name}", fam[name]["seen"][q] - fam[name]["unseen"][q])
                o(f"loss_{name}_matched", fam[name]["matched"][q] - fam[name]["unseen"][q])
    return out

per, cellrec = [], []; pt = stats(np.arange(len(TEST)), per, cellrec)
pd.DataFrame(per).to_csv(OUT / f"strategy_fixed_perstrategy{TAG}.csv", index=False)
pd.DataFrame(cellrec).to_csv(OUT / f"strategy_fixed_percell{TAG}.csv", index=False)
o = np.argsort(vT, kind="stable"); u, st = np.unique(vT[o], return_index=True); vr = dict(zip(u, np.split(o, st[1:])))
rng = np.random.default_rng(42); rec = []
for _ in tqdm(range(a.n_boot), desc="bootstrap over videos"):
    rec.append(stats(np.concatenate([vr[v] for v in rng.choice(u, len(u))])))
bs = pd.DataFrame(rec)
res = pd.DataFrame([{"detector": k.split("|")[0], "quantity": k.split("|")[1], "point": v,
                     "ci_low": bs[k].quantile(.025), "ci_high": bs[k].quantile(.975)} for k, v in pt.items()])
res.to_csv(OUT / f"strategy_fixed_all{TAG}.csv", index=False)
wide = res.pivot(index="detector", columns="quantity", values="point").reindex(DET)
cols = [f"{n}_{q}" for q in ["fabrication", "omission", "distortion"]
        for n in ["mixed", "within_generator", "within_strategy", "within_cell", "inflation_generator",
                  "inflation_strategy", "inflation_strategy_given_generator", "loss_strategy", "loss_strategy_matched",
                  "loss_strategy_cell", "loss_single_to_multi", "loss_multi_to_single"]]
wide[cols].to_csv(OUT / f"strategy_fixed_summary{TAG}.csv")
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
show = ["mixed", "within_generator", "within_strategy", "within_cell", "inflation_generator", "inflation_strategy",
        "inflation_strategy_given_generator", "loss_strategy", "loss_strategy_matched", "loss_strategy_cell",
        "loss_single_to_multi", "loss_single_to_multi_matched", "loss_multi_to_single", "loss_multi_to_single_matched"]
for d in ["tfidf", "tfidf+grounded"]:
    print(f"\n=== {d}: point [95% interval over videos] ===")
    r = res[res.detector == d].set_index("quantity")
    tab = pd.DataFrame({q: [f"{r.point[f'{n}_{q}']:.3f} [{r.ci_low[f'{n}_{q}']:.3f}, {r.ci_high[f'{n}_{q}']:.3f}]" for n in show]
                        for q in ["fabrication", "omission", "distortion", "ANY"]}, index=show)
    print(tab.to_string())
ps = pd.DataFrame(per); ps = ps[(ps.detector == "tfidf") & ps.model.isin(["seen", "unseen"])]
ps["category"] = ps.target.map({**{t: "fabrication" for t in FAB}, "H3": "omission", **{t: "distortion" for t in DIS}})
print("\n=== tfidf, loss by strategy (seen - unseen on the same reports) ===")
g = ps.dropna(subset=["category"]).groupby(["family", "strategy", "category", "model"]).auc.mean().unstack("model")
print((g.seen - g.unseen).unstack("category").round(3).to_string())
if a.smoke:
    print("\nSMOKE RUN on a subset of videos: these numbers only show that the code runs. They are not results.")
print(f"\nSaved strategy_fixed_all{TAG}.csv, strategy_fixed_summary{TAG}.csv, strategy_fixed_perstrategy{TAG}.csv "
      f"and strategy_fixed_percell{TAG}.csv in {OUT}")
