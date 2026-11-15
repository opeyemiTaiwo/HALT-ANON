#!/usr/bin/env python3
"""
Step 16 - analyses that need the per-judge verdicts (AiSX W1/Q1).

  A1  Within-judge transfer. Each judge scores exactly two source LLMs. For
      judge J and sources A -> B: train TF-IDF on J's labels for A (training
      videos), test on J's labels for B (test videos). Baseline: train and test
      on A with J's labels (same videos). The judge never changes, only the
      source, so a fabrication-specific drop here cannot be a judge-pair effect.
  A3  Per-source hallucination rates under AND (released rule), OR, and each
      single judge, within matched video-by-strategy cells, with paired
      cross-source differences; plus held-out-source TF-IDF under OR labels.

Paired bootstrap over videos (each video with all its reports). TF-IDF
vocabulary is fitted on training text only.

    python3 16_rebuttal_judges.py --raw panel_raw_judge_labels_full.csv \
        --labels ../../results/benchmark_labels.csv.gz --out ./rebuttal_out
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd, warnings
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from tqdm.auto import tqdm

warnings.filterwarnings("ignore")
H = ["H1", "H2", "H3", "H4", "H5", "H6"]
FAB, DIS = ["H1", "H5", "H6"], ["H2", "H4"]
SRC = ["Claude", "GPT", "Gemini"]
KEY = ["model", "technique", "video", "crime_type"]
VEC = dict(max_features=20000, ngram_range=(1, 2), min_df=5, sublinear_tf=True, strip_accents="unicode")

ap = argparse.ArgumentParser()
ap.add_argument("--raw", required=True)
ap.add_argument("--labels", default="../../results/benchmark_labels.csv.gz")
ap.add_argument("--out", default="./rebuttal_out")
ap.add_argument("--n-boot", type=int, default=1000)
args = ap.parse_args(); OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=True)

bench = pd.read_csv(args.labels)
bench["model_output"] = bench.model_output.fillna("")
raw = pd.read_csv(args.raw)
raw[H] = raw[H].where(raw[H] >= 0)                       # -1 = judge failure -> missing
assert (raw.judge != raw.model).all()

wide = raw.pivot_table(index=KEY, columns="judge", values=H, aggfunc="first")
wide.columns = [f"{h}_{j}" for h, j in wide.columns]
df = bench.merge(wide.reset_index(), on=KEY, how="left", validate="one_to_one")
for h in H:                                              # OR rule over the two judges present
    cols = [f"{h}_{j}" for j in SRC if f"{h}_{j}" in df]
    df[f"{h}_OR"] = df[cols].max(axis=1)
vid = df.video.to_numpy(); videos = np.unique(vid)
std_tr = (df.split_random == "train").to_numpy(); std_te = (df.split_random == "test").to_numpy()


def axes(v):
    return {"fabrication": np.nanmean([v[t] for t in FAB]), "omission": v["H3"],
            "distortion": np.nanmean([v[t] for t in DIS])}


def fit(tr, te, ycol):
    """Scores on te for each type, with labels from columns ycol(h)."""
    v = TfidfVectorizer(**VEC).fit(df.model_output[tr])
    Xtr, Xte = v.transform(df.model_output[tr]), v.transform(df.model_output[te])
    out = {}
    for h in H:
        y = df[ycol(h)].to_numpy()
        ok_tr, ok_te = ~np.isnan(y[tr]), ~np.isnan(y[te])
        if len(np.unique(y[tr][ok_tr])) < 2:
            out[h] = None; continue
        c = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)
        c.fit(Xtr[ok_tr], y[tr][ok_tr].astype(int))
        s = np.full(te.sum(), np.nan); s[ok_te] = c.predict_proba(Xte[ok_te])[:, 1]
        out[h] = (y[te], s)
    return out, np.where(te)[0]


def auc_rows(pred, rows):
    out = {}
    for h, v in pred.items():
        if v is None:
            out[h] = np.nan; continue
        y, s = v[0][rows], v[1][rows]; ok = ~np.isnan(y) & ~np.isnan(s)
        out[h] = roc_auc_score(y[ok], s[ok]) if len(np.unique(y[ok])) == 2 else np.nan
    return out


# ----------------------------------------------------------------- A1
conds = {}
for j in SRC:
    a, b = [s for s in SRC if s != j]
    for src, dst in [(a, b), (b, a)]:
        yc = lambda h, j=j: f"{h}_{j}"
        tr = (df.model.to_numpy() == src) & std_tr
        conds[f"J{j}:{src}->{src}"] = fit(tr, (df.model.to_numpy() == src) & std_te, yc)
        conds[f"J{j}:{src}->{dst}"] = fit(tr, (df.model.to_numpy() == dst) & std_te, yc)
# ----------------------------------------------------------------- A3 LOSO under OR vs AND
for s in SRC:
    tr, te = df.model.to_numpy() != s, df.model.to_numpy() == s
    conds[f"OR:loso_{s}"] = fit(tr, te, lambda h: f"{h}_OR")
    conds[f"AND:loso_{s}"] = fit(tr, te, lambda h: h)
conds["OR:standard"] = fit(std_tr, std_te, lambda h: f"{h}_OR")
conds["AND:standard"] = fit(std_tr, std_te, lambda h: h)
print("fitted", len(conds), "conditions")

vr = {}
for k, (_, ix) in conds.items():
    v = vid[ix]; o = np.argsort(v, kind="stable"); u, st = np.unique(v[o], return_index=True)
    vr[k] = dict(zip(u, np.split(o, st[1:])))


def comparisons(rows):
    """Drops for every within-judge transfer and for LOSO under AND / OR."""
    a = {k: axes(auc_rows(p, rows[k])) for k, (p, _) in conds.items()}
    r = {}
    for k in conds:
        if "->" in k:
            j, pair = k.split(":"); src, dst = pair.split("->")
            if src == dst:
                continue
            base = a[f"{j}:{src}->{src}"]
            d = {ax: a[k][ax] - base[ax] for ax in base}
            w = min(d["omission"], d["distortion"])
            for ax in d: r[f"{k}|{ax}"] = d[ax]
            r[f"{k}|ratio"] = d["fabrication"] / w if w < 0 else np.nan
    for rule in ["AND", "OR"]:
        f = {ax: np.nanmean([a[f"{rule}:loso_{s}"][ax] for s in SRC]) for ax in ["fabrication", "omission", "distortion"]}
        d = {ax: f[ax] - a[f"{rule}:standard"][ax] for ax in f}
        w = min(d["omission"], d["distortion"])
        for ax in d: r[f"{rule}_loso|{ax}"] = d[ax]
        r[f"{rule}_loso|ratio"] = d["fabrication"] / w if w < 0 else np.nan
    # pooled within-judge: mean over the six transfers
    for ax in ["fabrication", "omission", "distortion"]:
        r[f"within_judge_mean|{ax}"] = np.nanmean([r[x] for x in r if x.startswith("J") and x.endswith("|" + ax)])
    w = min(r["within_judge_mean|omission"], r["within_judge_mean|distortion"])
    r["within_judge_mean|ratio"] = r["within_judge_mean|fabrication"] / w if w < 0 else np.nan
    return r


full = {k: np.arange(len(ix)) for k, (_, ix) in conds.items()}
pt = comparisons(full)
rng = np.random.default_rng(42); rec = []
for b in tqdm(range(args.n_boot), desc="judge bootstrap", unit="resample"):
    draw = rng.choice(videos, len(videos), replace=True)
    rows = {k: np.concatenate([vr[k][v] for v in draw if v in vr[k]] or [np.array([], int)]) for k in conds}
    rec.append(comparisons(rows))
bs = pd.DataFrame(rec)
res = pd.DataFrame([{"comparison": k.split("|")[0], "quantity": k.split("|")[1], "point": pt[k],
                     "ci_low": np.nanpercentile(bs[k], 2.5), "ci_high": np.nanpercentile(bs[k], 97.5)} for k in pt])
res.to_csv(OUT / "A1_A3_judge_transfer.csv", index=False)
print(res.round(4).to_string(index=False))

# ----------------------------------------------------------------- A3 rates in matched cells
cells = df.groupby(["video", "technique"]).model.nunique()
full_cells = cells[cells == 3].index
m = df.set_index(["video", "technique"]).loc[full_cells].reset_index()
rate_rows = []
for rule, col in [("AND", lambda h: h), ("OR", lambda h: f"{h}_OR")] + [(f"judge_{j}", (lambda h, j=j: f"{h}_{j}")) for j in SRC]:
    for s in SRC:
        sub = m[m.model == s]
        r = {"rule": rule, "source": s, "n": len(sub)}
        for h in H:
            c = col(h)
            r[h] = sub[c].mean() if c in sub else np.nan
        r["fabrication_axis"] = np.nanmean([r[h] for h in FAB]); r["omission_axis"] = r["H3"]
        r["distortion_axis"] = np.nanmean([r[h] for h in DIS])
        rate_rows.append(r)
rates = pd.DataFrame(rate_rows)
rates.to_csv(OUT / "A3_rates_matched_cells.csv", index=False)
print(f"\nmatched video-by-strategy cells: {len(full_cells)}")
print(rates.round(3).to_string(index=False))
