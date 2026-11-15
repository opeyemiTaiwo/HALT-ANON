#!/usr/bin/env python3
"""
Step 23 - analyse the fixed external judge (AiSX W1/Q1). CPU.

Input: qwen_crossed_raw.csv from 19_qwen_crossed.py. Every report in its
crossed sample (one strategy per video, all three source LLMs) was labelled by
the same judge, Qwen3.8-27B, from outside the three families that wrote and
judged the corpus. The released panel labels for the same reports come from a
different judge pair for each source. Comparing the two on identical reports
isolates what the change of judges did.

  1. agreement: Qwen vs the human consensus on the 130-report subset, next to
     the panel's agreement on the same reports; Qwen vs panel on the crossed sample
  2. source ranking: per-source rates under Qwen and under the panel, with
     video-clustered intervals for the paired differences
  3. detection: TF-IDF trained and tested on the crossed sample with Qwen labels
     and, separately, with panel labels. Standard = 5-fold cross-validation
     grouped by video (all sources). Held-out source = for each source, the same
     5 video folds, training on the OTHER two sources' training-fold videos and
     testing on the held-out source's test-fold videos (source- and
     video-disjoint). Base-rate control as in the paper. Paired bootstrap over videos.

    python3 23_rebuttal_qwen.py --qwen qwen_crossed_raw.csv --labels benchmark_labels.csv.gz \
        --rater-a Rater-A-scores-807.xlsx --rater-b Rater-B-scores-807.xlsx --out rebuttal/qwen
"""
import argparse, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, cohen_kappa_score
from sklearn.model_selection import GroupKFold
from tqdm.auto import tqdm

warnings.filterwarnings("ignore")
H = ["H1", "H2", "H3", "H4", "H5", "H6"]; FAB, DIS = ["H1", "H5", "H6"], ["H2", "H4"]
SRC = ["Claude", "GPT", "Gemini"]; JOIN = ["model", "technique", "video"]
VEC = dict(max_features=20000, ngram_range=(1, 2), min_df=5, sublinear_tf=True, strip_accents="unicode")
ap = argparse.ArgumentParser()
ap.add_argument("--qwen", required=True); ap.add_argument("--labels", required=True)
ap.add_argument("--rater-a", required=True); ap.add_argument("--rater-b", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--n-boot", type=int, default=1000)
a = ap.parse_args(); OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)

bench = pd.read_csv(a.labels); bench["row"] = np.arange(len(bench)); bench["model_output"] = bench.model_output.fillna("")
q = pd.read_csv(a.qwen)
q = q[q.parsed == 1].drop_duplicates("row")
d = q.merge(bench[["row", "model_output"] + H], on="row", how="left", validate="one_to_one")
print(f"Qwen verdicts: {len(q)} parsed; crossed {int((q['sample'] == 'crossed').sum())}")

# ---------------------------------------------------------------- 1. agreement
ra, rb = pd.read_excel(a.rater_a), pd.read_excel(a.rater_b)
hum = ra[JOIN].copy()
for h in H:
    hum[f"human_{h}"] = np.where(ra[f"human_{h}"] == rb[f"human_{h}"], ra[f"human_{h}"], np.nan)
g = hum.merge(d, on=JOIN, how="inner")
agree = []
for h in H:
    ok = g[f"human_{h}"].notna()
    agree.append({"type": h, "n_rater_agreed": int(ok.sum()),
                  "kappa_qwen_vs_human": cohen_kappa_score(g.loc[ok, f"human_{h}"].astype(int), g.loc[ok, f"qwen_{h}"].astype(int)),
                  "kappa_panel_vs_human": cohen_kappa_score(g.loc[ok, f"human_{h}"].astype(int), g.loc[ok, h].astype(int))})
c = d[d["sample"] == "crossed"].reset_index(drop=True)
for r in agree:
    h = r["type"]; r["kappa_qwen_vs_panel_crossed"] = cohen_kappa_score(c[h], c[f"qwen_{h}"].astype(int))
agree = pd.DataFrame(agree); agree.to_csv(OUT / "agreement.csv", index=False)
print(f"human-subset reports matched: {len(g)}"); print(agree.round(3).to_string(index=False))

# ---------------------------------------------------------------- 2. rates and ranking
vid = c.video.to_numpy(); videos = np.unique(vid); src = c.model.to_numpy()
vrows = {v: np.where(vid == v)[0] for v in videos}


def rates(rows, pre):
    out = {}
    for s in SRC:
        r = rows[src[rows] == s]
        out[s] = {"fabrication": np.mean([c[f"{pre}{h}"].to_numpy()[r].mean() for h in FAB]),
                  "omission": c[f"{pre}H3"].to_numpy()[r].mean(),
                  "distortion": np.mean([c[f"{pre}{h}"].to_numpy()[r].mean() for h in DIS])}
    return out


def rank_stats(rows):
    o = {}
    for lab, pre in [("qwen", "qwen_"), ("panel", "")]:
        R = rates(rows, pre)
        for ax in ["fabrication", "omission", "distortion"]:
            for s in SRC:
                o[f"{lab}|{ax}|rate_{s}"] = R[s][ax]
            for x, y in [("Claude", "GPT"), ("Gemini", "GPT"), ("Claude", "Gemini")]:
                o[f"{lab}|{ax}|{x}-{y}"] = R[x][ax] - R[y][ax]
    return o


allr = np.arange(len(c)); pt = rank_stats(allr); rng = np.random.default_rng(42)
bs = pd.DataFrame([rank_stats(np.concatenate([vrows[v] for v in rng.choice(videos, len(videos))]))
                   for _ in tqdm(range(a.n_boot), desc="ranking bootstrap")])
rank = pd.DataFrame([{"labels": k.split("|")[0], "axis": k.split("|")[1], "quantity": k.split("|")[2], "point": v,
                      "ci_low": bs[k].quantile(.025), "ci_high": bs[k].quantile(.975)} for k, v in pt.items()])
rank.to_csv(OUT / "source_rates.csv", index=False)

# ---------------------------------------------------------------- 3. detection under each label set
folds = list(GroupKFold(n_splits=5).split(c, groups=vid))
P = {}   # (labels, condition) -> {h: oof scores}


def fit_scores(tr, te, ycols):
    v = TfidfVectorizer(**VEC).fit(c.model_output.iloc[tr])
    Xtr, Xte = v.transform(c.model_output.iloc[tr]), v.transform(c.model_output.iloc[te])
    out = {}
    for h, col in ycols.items():
        y = c[col].to_numpy().astype(int)
        if len(np.unique(y[tr])) < 2:
            out[h] = np.full(len(te), y[tr].mean()); continue
        out[h] = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42).fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]
    return out


for lab, pre in [("qwen", "qwen_"), ("panel", "")]:
    cols = {h: f"{pre}{h}" for h in H}
    std, base = {h: np.full(len(c), np.nan) for h in H}, {h: np.full(len(c), np.nan) for h in H}
    for tr, te in tqdm(folds, desc=f"{lab} standard"):
        s = fit_scores(tr, te, cols)
        for h in H:
            std[h][te] = s[h]
            prev = c.iloc[tr].groupby("model")[cols[h]].mean()
            base[h][te] = c.model.iloc[te].map(prev).to_numpy()
    P[(lab, "standard")], P[(lab, "base")] = std, base
    for held in SRC:
        sc = {h: np.full(len(c), np.nan) for h in H}
        for tr, te in tqdm(folds, desc=f"{lab} held-out {held}"):
            tr2, te2 = tr[src[tr] != held], te[src[te] == held]
            s = fit_scores(tr2, te2, cols)
            for h in H:
                sc[h][te2] = s[h]
        P[(lab, f"heldout_{held}")] = sc


def auc(lab, cond, h, rows):
    y = c[f"{'qwen_' if lab == 'qwen' else ''}{h}"].to_numpy().astype(int)[rows]; p = P[(lab, cond)][h][rows]
    ok = ~np.isnan(p)
    return roc_auc_score(y[ok], p[ok]) if ok.sum() and len(np.unique(y[ok])) == 2 else np.nan


def ax(v):
    return {"fabrication": np.nanmean([v[h] for h in FAB]), "omission": v["H3"], "distortion": np.nanmean([v[h] for h in DIS])}


def det_stats(rows):
    o = {}
    for lab in ["qwen", "panel"]:
        sd = {h: auc(lab, "standard", h, rows) for h in H}; br = {h: auc(lab, "base", h, rows) for h in H}
        ho = {h: np.nanmean([auc(lab, f"heldout_{s}", h, rows) for s in SRC]) for h in H}
        for h in H:
            o[f"{lab}|{h}|standard"] = sd[h]; o[f"{lab}|{h}|heldout"] = ho[h]; o[f"{lab}|{h}|base_rate"] = br[h]
            o[f"{lab}|{h}|base_fraction"] = (br[h] - .5) / (sd[h] - .5)
        A, B = ax(sd), ax(ho)
        dr = {k: B[k] - A[k] for k in A}
        for k in dr:
            o[f"{lab}|{k}|standard"] = A[k]; o[f"{lab}|{k}|heldout"] = B[k]; o[f"{lab}|{k}|drop"] = dr[k]
        w = min(dr["omission"], dr["distortion"])
        o[f"{lab}|ratio|fab_over_worst_other"] = dr["fabrication"] / w if w < 0 else np.nan
        o[f"{lab}|gap|fab_minus_mean_other"] = dr["fabrication"] - np.mean([dr["omission"], dr["distortion"]])
    return o


pt = det_stats(allr)
bs = pd.DataFrame([det_stats(np.concatenate([vrows[v] for v in rng.choice(videos, len(videos))]))
                   for _ in tqdm(range(a.n_boot), desc="detection bootstrap")])
det = pd.DataFrame([{"labels": k.split("|")[0], "target": k.split("|")[1], "quantity": k.split("|")[2], "point": v,
                     "ci_low": bs[k].quantile(.025), "ci_high": bs[k].quantile(.975)} for k, v in pt.items()])
det.to_csv(OUT / "detection.csv", index=False)
(OUT / "QWEN.md").write_text("# Fixed external judge (Qwen3.8-27B)\n\n## Agreement\n" + agree.round(3).to_markdown(index=False)
                             + "\n\n## Source rates\n" + rank.round(3).to_markdown(index=False)
                             + "\n\n## Detection\n" + det.round(3).to_markdown(index=False) + "\n")
print(rank[rank.quantity.str.contains("-")].round(3).to_string(index=False))
print(det[det.target.isin(["fabrication", "omission", "distortion", "ratio", "gap"])].round(3).to_string(index=False))
