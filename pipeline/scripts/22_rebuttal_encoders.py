#!/usr/bin/env python3
"""
Step 22 - intervals for the fine-tuned encoders (AiSX Q2, 4ntN W1). CPU.

Reads the per-report predictions written by 18_encoder_preds.py and computes,
for every encoder and seed, the same quantities as 14_rebuttal_core.py for
TF-IDF: standard-split AUC, held-out-source (LOSO) and strict (source- and
video-disjoint) drops on the fabrication / omission / distortion axes, the
fabrication-to-worst-other ratio overall and per held-out fold, with a paired
bootstrap over videos (one draw shared by every condition). Seeds are
summarised as mean and SD across seeds.

    python3 22_rebuttal_encoders.py --labels ../../results/benchmark_labels.csv.gz \
        --preds rebuttal/encoder_preds --out rebuttal/encoders --n-boot 1000
"""
import argparse, glob, os, re
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from tqdm.auto import tqdm

H = ["H1", "H2", "H3", "H4", "H5", "H6"]; T = H + ["any_hallucination"]
FAB, DIS = ["H1", "H5", "H6"], ["H2", "H4"]
SRC = ["Claude", "GPT", "Gemini"]
ap = argparse.ArgumentParser()
ap.add_argument("--labels", required=True); ap.add_argument("--preds", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--n-boot", type=int, default=1000)
a = ap.parse_args(); OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
lab = pd.read_csv(a.labels, usecols=["video"] + T)
Y = {t: lab[t].to_numpy() for t in T}; vid = lab.video.to_numpy()

runs = {}   # (encoder, seed) -> {condition: (rows, {t: scores})}
for f in sorted(glob.glob(os.path.join(a.preds, "**", "*.csv.gz"), recursive=True)):
    m = re.match(r"(.+?)__(.+)_s(\d+)\.csv\.gz$", os.path.basename(f))
    if not m:
        continue
    enc, cond, seed = m.group(1), m.group(2), int(m.group(3))
    d = pd.read_csv(f)
    runs.setdefault((enc, seed), {})[cond] = (d.row.to_numpy(), {t: d[f"p_{t}"].to_numpy() for t in T})
need = {"random"} | {f"heldout_model_{s}" for s in SRC} | {f"strict_{s}" for s in SRC}
runs = {k: v for k, v in runs.items() if need <= set(v)}
print("complete runs:", sorted(runs))


def index_by_video(rows):
    v = vid[rows]; o = np.argsort(v, kind="stable"); u, st = np.unique(v[o], return_index=True)
    return dict(zip(u, np.split(o, st[1:])))


VR = {k: {c: index_by_video(r) for c, (r, _) in v.items()} for k, v in runs.items()}


def auc(run, c, t, pos):
    rows, P = runs[run][c]; y = Y[t][rows][pos]; p = P[t][pos]
    return roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan


def axes(v):
    return {"fabrication": np.nanmean([v[t] for t in FAB]), "omission": v["H3"],
            "distortion": np.nanmean([v[t] for t in DIS]), "ANY": v["any_hallucination"]}


def stats(run, pos):
    A = {c: axes({t: auc(run, c, t, pos[c]) for t in T}) for c in runs[run]}
    out = {f"standard|{k}": v for k, v in A["random"].items()}
    for fam, pre in [("loso", "heldout_model_"), ("strict", "strict_")]:
        folds = [A[pre + s] for s in SRC]
        mean = {k: np.nanmean([f[k] for f in folds]) for k in A["random"]}
        for name, val in [("mean", mean)] + list(zip(SRC, folds)):
            d = {k: val[k] - A["random"][k] for k in val}
            w = min(d["omission"], d["distortion"])
            for k in d:
                out[f"{fam}_{name}|drop_{k}"] = d[k]
            out[f"{fam}_{name}|ratio"] = d["fabrication"] / w if w < 0 else np.nan
            out[f"{fam}_{name}|gap"] = d["fabrication"] - np.mean([d["omission"], d["distortion"]])
    return out


videos = np.unique(vid); rows_all = []
for run in tqdm(sorted(runs), desc="runs"):
    full = {c: np.arange(len(r)) for c, (r, _) in runs[run].items()}
    pt = stats(run, full)
    rng = np.random.default_rng(42); rec = []
    for _ in tqdm(range(a.n_boot), desc=f"{run[0]} s{run[1]} bootstrap", leave=False):
        d = rng.choice(videos, len(videos), replace=True)
        pos = {c: np.concatenate([VR[run][c][v] for v in d if v in VR[run][c]]) for c in runs[run]}
        rec.append(stats(run, pos))
    bs = pd.DataFrame(rec)
    for k, v in pt.items():
        rows_all.append({"encoder": run[0], "seed": run[1], "condition": k.split("|")[0], "quantity": k.split("|")[1],
                         "point": v, "ci_low": bs[k].quantile(.025), "ci_high": bs[k].quantile(.975)})
res = pd.DataFrame(rows_all); res.to_csv(OUT / "encoder_intervals.csv", index=False)
seeds = (res.groupby(["encoder", "condition", "quantity"]).point.agg(["mean", "std", "count"]).reset_index())
seeds.to_csv(OUT / "encoder_seed_summary.csv", index=False)
key = res[res.condition.isin(["standard", "loso_mean", "strict_mean", "loso_Claude", "loso_GPT", "loso_Gemini",
                               "strict_Claude", "strict_GPT", "strict_Gemini"])
          & res.quantity.isin(["fabrication", "omission", "distortion", "ANY", "drop_fabrication", "drop_omission",
                               "drop_distortion", "drop_ANY", "ratio", "gap"])]
(OUT / "ENCODERS.md").write_text("# Encoder intervals (paired video bootstrap)\n\n" + key.round(3).to_markdown(index=False)
                                 + "\n\n# Across seeds\n\n" + seeds.round(4).to_markdown(index=False) + "\n")
print(key[key.condition.isin(["standard", "loso_mean", "strict_mean"]) | (key.quantity == "ratio")].round(3).to_string(index=False))
