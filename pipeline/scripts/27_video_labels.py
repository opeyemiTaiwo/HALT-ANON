"""Video-grounded labels for the 130 human-validated HALT reports.

Compares labels made by watching the clips (two raters, blind to source LLM,
strategy, UCA reference and earlier labels) with
  * the released panel labels (LLM judges, text vs UCA reference), and
  * the earlier text-based human labels (Rater-A/B-scores-807.xlsx),
and tests whether the panel's labelling error differs by source LLM.

Usage:
  python 27_video_labels.py --key HALT_video_KEY_do_not_share.csv \
      --video-a HALT_video_labels_RaterA.xlsx --video-b HALT_video_labels_RaterB.xlsx \
      --labels results/benchmark_labels.csv.gz \
      --text-a data/Rater-A-scores-807.xlsx --text-b data/Rater-B-scores-807.xlsx \
      --out results/video_labels
All intervals: 1,000 bootstrap resamples of videos (each video keeps all its
reports), one shared draw for every quantity, percentile 95%.
"""
import argparse, pathlib, sys
import numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score
from tqdm.auto import tqdm

H = ["H1", "H2", "H3", "H4", "H5", "H6"]
FAB = ["H1", "H5", "H6"]
AXES = {"fabrication": ["H1", "H5", "H6"], "omission": ["H3"], "distortion": ["H2", "H4"]}

ap = argparse.ArgumentParser()
for a in ("key", "video-a", "video-b", "labels", "text-a", "text-b", "out"):
    ap.add_argument("--" + a, required=True)
ap.add_argument("--n-boot", type=int, default=1000)
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()
out = pathlib.Path(args.out); out.mkdir(parents=True, exist_ok=True)

key = pd.read_csv(args.key)

def read_video(path, tag):
    x = pd.read_excel(path, sheet_name="Labels")
    x = x.rename(columns={c: c for c in x.columns})
    if "item_id" not in x.columns or set(H) - set(x.columns):
        sys.exit(f"{path}: expected columns item_id and H1..H6")
    x = x[["item_id"] + H + [c for c in x.columns if c.startswith("true detail")]].copy()
    x.columns = ["item_id"] + [f"{h}_{tag}" for h in H] + ([f"truedetail_{tag}"] if x.shape[1] > 7 else [])
    vals = x[[f"{h}_{tag}" for h in H]]
    missing = vals.isna().any(axis=1)
    bad = ~vals.isin([0, 1, 0.0, 1.0]) & vals.notna()
    if bad.any().any():
        sys.exit(f"{path}: values other than 0/1 in rows {list(x.item_id[bad.any(axis=1)])}")
    if missing.any():
        print(f"WARNING {path}: {int(missing.sum())} items not fully labelled; they are left out: {list(x.item_id[missing])[:10]}")
    return x

va, vb = read_video(args.video_a, "va"), read_video(args.video_b, "vb")
if set(va.item_id) != set(key.item_id) or set(vb.item_id) != set(key.item_id):
    sys.exit("item IDs in a workbook do not match the key")

bench = pd.read_csv(args.labels, usecols=["video", "model", "technique"] + H)
bench = bench.rename(columns={h: f"{h}_panel" for h in H})
def read_text(path, tag):
    t = pd.read_excel(path)[["video", "model", "technique"] + [f"human_{h}" for h in H]]
    return t.rename(columns={f"human_{h}": f"{h}_{tag}" for h in H})

d = (key.merge(va, on="item_id").merge(vb, on="item_id")
        .merge(bench, on=["video", "model", "technique"], how="left")
        .merge(read_text(args.text_a, "ta"), on=["video", "model", "technique"], how="left")
        .merge(read_text(args.text_b, "tb"), on=["video", "model", "technique"], how="left"))
assert len(d) == 130 and d[[f"{h}_panel" for h in H]].notna().all().all()

for h in H:
    for pre in ("v", "t"):
        a, b = d[f"{h}_{pre}a"], d[f"{h}_{pre}b"]
        d[f"{h}_{pre}cons"] = np.where(a.notna() & b.notna() & (a == b), a, np.nan)
for ax, hs in AXES.items():
    for src in ("panel", "va", "vb"):
        d[f"{ax}_{src}"] = d[[f"{h}_{src}" for h in hs]].max(axis=1, skipna=False)

def kappa(x, y):
    m = x.notna() & y.notna()
    x, y = x[m].astype(int), y[m].astype(int)
    if len(x) < 5 or x.nunique() < 2 and y.nunique() < 2:
        return np.nan
    return cohen_kappa_score(x, y)

def stats(df):
    """Every quantity reported, on one (possibly resampled) frame."""
    r = {}
    for h in H:
        r[f"kappa_video_raters_{h}"] = kappa(df[f"{h}_va"], df[f"{h}_vb"])
        r[f"kappa_panel_vs_videocons_{h}"] = kappa(df[f"{h}_panel"], df[f"{h}_vcons"])
        r[f"kappa_textcons_vs_videocons_{h}"] = kappa(df[f"{h}_tcons"], df[f"{h}_vcons"])
        r[f"kappa_panel_vs_videoA_{h}"] = kappa(df[f"{h}_panel"], df[f"{h}_va"])
        r[f"kappa_panel_vs_videoB_{h}"] = kappa(df[f"{h}_panel"], df[f"{h}_vb"])
        m = df[f"{h}_vcons"].notna()
        for s in ("Claude", "GPT", "Gemini"):
            ms = m & (df.model == s)
            r[f"panel_minus_video_{h}_{s}"] = (df.loc[ms, f"{h}_panel"].mean() - df.loc[ms, f"{h}_vcons"].mean()) if ms.sum() else np.nan
            pos = ms & (df[f"{h}_panel"] == 1)
            r[f"false_pos_rate_{h}_{s}"] = (df.loc[pos, f"{h}_vcons"] == 0).mean() if pos.sum() else np.nan
        bias = [r[f"panel_minus_video_{h}_{s}"] for s in ("Claude", "GPT", "Gemini")]
        r[f"bias_spread_{h}"] = np.nanmax(bias) - np.nanmin(bias) if np.isfinite(bias).sum() >= 2 else np.nan
    for ax in AXES:
        r[f"kappa_panel_vs_videoA_axis_{ax}"] = kappa(df[f"{ax}_panel"], df[f"{ax}_va"])
        r[f"kappa_panel_vs_videoB_axis_{ax}"] = kappa(df[f"{ax}_panel"], df[f"{ax}_vb"])
    return r

point = stats(d)
rng = np.random.default_rng(args.seed)
vids = d.video.unique(); groups = {v: d.index[d.video == v].to_numpy() for v in vids}
boot = []
for _ in tqdm(range(args.n_boot), desc="bootstrap over videos"):
    draw = rng.choice(vids, size=len(vids), replace=True)
    boot.append(stats(d.loc[np.concatenate([groups[v] for v in draw])].reset_index(drop=True)))
boot = pd.DataFrame(boot)
res = pd.DataFrame({"estimate": pd.Series(point),
                    "ci_low": boot.quantile(0.025), "ci_high": boot.quantile(0.975)})
res.index.name = "quantity"; res.to_csv(out / "video_labels_all.csv")

# readable tables -------------------------------------------------------------
rel = []
for h in H:
    rel.append(dict(type=h,
        n_video_agree=int(d[f"{h}_vcons"].notna().sum()),
        video_rater_rater=point[f"kappa_video_raters_{h}"],
        panel_vs_video=point[f"kappa_panel_vs_videocons_{h}"],
        text_humans_vs_video=point[f"kappa_textcons_vs_videocons_{h}"],
        panel_vs_videoA=point[f"kappa_panel_vs_videoA_{h}"],
        panel_vs_videoB=point[f"kappa_panel_vs_videoB_{h}"],
        prevalence_panel=d[f"{h}_panel"].mean(), prevalence_video=d[f"{h}_vcons"].mean()))
rel = pd.DataFrame(rel); rel.to_csv(out / "video_reliability.csv", index=False)

src = []
for h in H:
    for s in ("Claude", "GPT", "Gemini"):
        k = f"panel_minus_video_{h}_{s}"; f = f"false_pos_rate_{h}_{s}"
        src.append(dict(type=h, source=s, panel_minus_video=res.loc[k, "estimate"], pmv_low=res.loc[k, "ci_low"], pmv_high=res.loc[k, "ci_high"],
                        false_pos_rate=res.loc[f, "estimate"], fpr_low=res.loc[f, "ci_low"], fpr_high=res.loc[f, "ci_high"]))
src = pd.DataFrame(src); src.to_csv(out / "panel_error_by_source.csv", index=False)

td = {}
for tag in ("va", "vb"):
    col = f"truedetail_{tag}"
    if col in d:
        td[tag] = d.groupby("model")[col].apply(lambda s: (s.astype(str).str.lower().str.strip() == "yes").mean()).to_dict()

with open(out / "VIDEO_LABELS.md", "w") as fh:
    fh.write("# Video-grounded labels: results\n\n")
    fh.write(f"Reports: {len(d)}; videos: {d.video.nunique()}; bootstrap resamples: {args.n_boot}.\n\n")
    fh.write("## Agreement (Cohen's kappa)\n\n" + rel.round(3).to_markdown(index=False) + "\n\n")
    fh.write("## Panel minus video prevalence, and panel false-positive rate, by source\n\n" + src.round(3).to_markdown(index=False) + "\n\n")
    fh.write("## Spread of panel bias across sources (max minus min), with 95% interval\n\n")
    for h in H:
        k = f"bias_spread_{h}"; fh.write(f"- {h}: {res.loc[k,'estimate']:.3f} [{res.loc[k,'ci_low']:.3f}, {res.loc[k,'ci_high']:.3f}]\n")
    if td:
        fh.write("\n## Share of reports with a true detail a summary may omit, by source\n\n")
        for tag, v in td.items(): fh.write(f"- rater {tag[-1].upper()}: " + ", ".join(f"{k} {x:.2f}" for k, x in v.items()) + "\n")
print("wrote", out)
print(rel.round(3).to_string(index=False))
