#!/usr/bin/env python3
"""
Step 20 - does the source shortcut appear outside our corpus? (zzjs W2, AiSX W1)

RAGTruth (Niu et al., ACL 2024): 2,965 prompts (QA, data-to-text, news
summarisation), each answered by the same six LLMs, every response labelled by
human annotators at span level. It is crossed over generators like HALT, and its
labels come from people, not an LLM panel, so there is no judge-pair confound.

Label mapping (response level):
  baseless  = any "Evident/Subtle Baseless Info" span   (our fabrication axis)
  conflict  = any "Evident/Subtle Conflict" span        (our distortion axis)
  any       = either
RAGTruth has no omission label.

Same protocol as HALT, TF-IDF + logistic regression (balanced), vocabulary fitted
on training text only:
  standard   train on the official train prompts, test on the official test prompts
  logo       leave one generator out: train on the other five generators'
             train prompts, test on the held-out generator's test prompts
             (generator- AND prompt-disjoint, the strict version)
  within     train and test on one generator
  base-rate  text-blind control: the training prevalence of the response's generator
Paired bootstrap over prompts (each prompt with all its responses), pooled and
per task type.

CPU only, a few minutes.
    git clone --depth 1 https://github.com/ParticleMedia/RAGTruth.git
    python3 20_ragtruth.py --data RAGTruth/dataset --out ./rebuttal_out/ragtruth
"""
import argparse, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from tqdm.auto import tqdm

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--data", default="RAGTruth/dataset")
ap.add_argument("--out", default="./rebuttal_out/ragtruth")
ap.add_argument("--n-boot", type=int, default=1000)
args = ap.parse_args(); OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=True)

r = pd.read_json(Path(args.data) / "response.jsonl", lines=True, dtype={"source_id": str, "id": str})
s = pd.read_json(Path(args.data) / "source_info.jsonl", lines=True, dtype={"source_id": str})
df = r.merge(s[["source_id", "task_type"]], on="source_id", how="left", validate="many_to_one")
types = df.labels.apply(lambda L: {l["label_type"] for l in L})
df["baseless"] = types.apply(lambda t: int(any("Baseless" in x for x in t)))
df["conflict"] = types.apply(lambda t: int(any("Conflict" in x for x in t)))
df["any"] = ((df.baseless + df.conflict) > 0).astype(int)
df["response"] = df.response.fillna("")
assert df.groupby("source_id").split.nunique().max() == 1, "official split is not prompt-disjoint"
T = ["baseless", "conflict", "any"]
GEN = sorted(df.model.unique())
gm = df.model.to_numpy(); tr_p = (df.split == "train").to_numpy(); te_p = ~tr_p
print(f"{len(df)} responses, {df.source_id.nunique()} prompts, generators: {GEN}")
prev = df.groupby("model")[T].mean().round(3); print(prev)
prev.to_csv(OUT / "prevalence_by_generator.csv")

VEC = dict(max_features=20000, ngram_range=(1, 2), min_df=5, sublinear_tf=True, strip_accents="unicode")


def fit(tr, te):
    v = TfidfVectorizer(**VEC).fit(df.response[tr])
    Xtr, Xte = v.transform(df.response[tr]), v.transform(df.response[te])
    out = {}
    for t in T:
        y = df[t].to_numpy()
        c = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42).fit(Xtr, y[tr])
        out[t] = c.predict_proba(Xte)[:, 1]
    return out


def base(tr, te):
    p = df[tr].groupby("model")[T].mean()
    return {t: df.loc[te, "model"].map(p[t]).to_numpy(float) for t in T}


conds = {"standard": (tr_p, te_p, fit), "base_standard": (tr_p, te_p, base)}
for g in GEN:
    conds[f"logo_{g}"] = ((gm != g) & tr_p, (gm == g) & te_p, fit)
    conds[f"within_{g}"] = ((gm == g) & tr_p, (gm == g) & te_p, fit)
P, IDX = {}, {}
for k, (a, b, f) in tqdm(conds.items(), desc="fitting", unit="cond"):
    P[k] = f(a, b); IDX[k] = np.where(b)[0]

src = df.source_id.to_numpy(); task = df.task_type.to_numpy()
rows_by = {}
for k, ix in IDX.items():
    v = src[ix]; o = np.argsort(v, kind="stable"); u, st = np.unique(v[o], return_index=True)
    rows_by[k] = dict(zip(u, np.split(o, st[1:])))


def auc(k, t, rows, tk=None):
    ix = IDX[k][rows]
    if tk is not None:
        keep = task[ix] == tk; rows, ix = rows[keep], ix[keep]
    y = df[t].to_numpy()[ix]; p = P[k][t][rows]
    return roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan


def stats(rows):
    out = {}
    for tk in [None] + sorted(df.task_type.unique()):
        nm = tk or "ALL"
        a = {k: {t: auc(k, t, rows[k], tk) for t in T} for k in P}
        for t in T:
            sd, lg = a["standard"][t], np.nanmean([a[f"logo_{g}"][t] for g in GEN])
            wi = np.nanmean([a[f"within_{g}"][t] for g in GEN])
            out[f"{nm}|{t}|standard"] = sd; out[f"{nm}|{t}|logo"] = lg; out[f"{nm}|{t}|within"] = wi
            out[f"{nm}|{t}|base_rate"] = a["base_standard"][t]
            out[f"{nm}|{t}|logo_drop"] = lg - sd; out[f"{nm}|{t}|within_drop"] = wi - sd
            out[f"{nm}|{t}|base_fraction"] = (a["base_standard"][t] - .5) / (sd - .5)
        db, dc = out[f"{nm}|baseless|logo_drop"], out[f"{nm}|conflict|logo_drop"]
        out[f"{nm}|ratio|logo_baseless_over_conflict"] = db / dc if dc < 0 else np.nan
        out[f"{nm}|gap|logo_baseless_minus_conflict"] = db - dc
        for g in GEN:
            for t in T:
                out[f"{nm}|{t}|logo_{g}"] = a[f"logo_{g}"][t]
    return out


full = {k: np.arange(len(ix)) for k, ix in IDX.items()}
pt = stats(full)
prompts = np.unique(src); rng = np.random.default_rng(42); rec = []
for _ in tqdm(range(args.n_boot), desc="prompt bootstrap", unit="resample"):
    d = rng.choice(prompts, len(prompts), replace=True)
    rec.append(stats({k: np.concatenate([rows_by[k][p] for p in d if p in rows_by[k]]) for k in IDX}))
bs = pd.DataFrame(rec)
res = pd.DataFrame([{"task": k.split("|")[0], "target": k.split("|")[1], "quantity": k.split("|")[2],
                     "point": pt[k], "ci_low": np.nanpercentile(bs[k], 2.5),
                     "ci_high": np.nanpercentile(bs[k], 97.5)} for k in pt])
res.to_csv(OUT / "ragtruth_results.csv", index=False)
show = res[~res.quantity.str.startswith("logo_") | res.quantity.isin(["logo_drop", "logo_baseless_over_conflict", "logo_baseless_minus_conflict"])]
(OUT / "RAGTRUTH.md").write_text("# RAGTruth, HALT protocol\n\n" + prev.to_markdown() + "\n\n" + show.round(3).to_markdown(index=False) + "\n")
print(show.round(3).to_string(index=False))
