#!/usr/bin/env python3
"""
Step 38 - exact split of the mixed AUC, and RAGTruth by task (CPU, a few minutes).

Uses fixed_test_scoring.py (same folder). Two parts; each runs when its inputs are given.

A  HALT corpus, from the predictions saved by step 37 (no retraining).
   For the model trained on all generators and strategies, every positive-negative
   pair of test reports is either from one source or from two. The mixed AUC is
   split exactly into

       inflation = mixed - within_mean = between_term + weighting_term

   between_term   what the detector gains by ranking sources against each other
   weighting_term the effect of weighting each source by its number of pairs
                  instead of equally

   once with the generator as the source and once with the prompting strategy.
   It then repeats the split for the strategy inside each generator, which shows how
   much mixing eight strategies adds once the generator is already fixed.
   Categories: fabrication = mean of H1, H5, H6; omission = H3; distortion = mean of H2, H4.

B  RAGTruth, refitted exactly as in step 36 (TF-IDF, all generators, and six
   leave-one-generator-out models). Reports the same fixed-test quantities and the
   same split, for all test responses and separately for each of the three tasks.
   The "all tasks" rows must reproduce ragtruth_fixed.csv from step 36.

Intervals: 95% percentile, 1,000 resamples of videos (A) or prompts (B), seed 42.

    python3 38_decomposition_and_tasks.py --out ../../results/rebuttal/decomposition \
        --labels ../../results/benchmark_labels.csv.gz \
        --pred-dir ../../results/rebuttal/fixed_test_strategy/predictions \
        --ragtruth RAGTruth/dataset

Outputs: halt_decomposition.csv (A), ragtruth_by_task.csv and ragtruth_task_generator.csv (B).
"""
import argparse, os, sys
from pathlib import Path
import numpy as np, pandas as pd
from tqdm.auto import tqdm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fixed_test_scoring import auc, within_auc, mixing_decomposition, bootstrap

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--n-boot", type=int, default=1000)
ap.add_argument("--labels"); ap.add_argument("--pred-dir"); ap.add_argument("--ragtruth")
a = ap.parse_args(); OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
TERMS = ["mixed", "within_mean", "inflation", "between_term", "weighting_term", "between_share", "within_pairs", "between_pairs"]
fmt = lambda r: f"{r.point:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}]"

# ============================================================ A. HALT, from saved predictions
if a.labels and a.pred_dir:
    f = Path(a.pred_dir) / "all.npz"
    if not f.exists():
        print(f"A skipped: {f} not found. Run step 37 (fixed-test scoring across strategies) first; it saves this file.")
    else:
        H = ["H1", "H2", "H3", "H4", "H5", "H6"]; FAB, DIS = ["H1", "H5", "H6"], ["H2", "H4"]
        CAT = {"fabrication": FAB, "omission": ["H3"], "distortion": DIS}
        df = pd.read_csv(a.labels, usecols=["model", "technique", "video", "split_random"] + H)
        te = np.where((df.split_random == "test").to_numpy())[0]; z = np.load(f)
        assert int(z["n_test"]) == len(te), "the predictions were made on a different test set"
        y = {t: df[t].to_numpy()[te] for t in H}
        grp = {"generator": df.model.to_numpy()[te], "strategy": df.technique.to_numpy()[te]}; vid = df.video.to_numpy()[te]
        rows_out = []
        for det in ["tfidf", "tfidf+grounded"]:
            p = {t: z[f"{det}|{t}"] for t in H}
            for src in grp:
                def stats(rows, det=det, src=src, p=p):
                    d = {t: mixing_decomposition(y[t][rows], p[t][rows], grp[src][rows]) for t in H}
                    out = {f"{c}|{k}": float(np.mean([d[t][k] for t in ts])) for c, ts in CAT.items() for k in TERMS}
                    out.update({f"{t}|{k}": d[t][k] for t in H for k in TERMS}); return out
                ci = bootstrap(stats, vid, a.n_boot, 42, lambda it: tqdm(it, desc=f"A {det}, source = {src}"))
                for k, (pt, lo, hi) in ci.items():
                    rows_out.append({"detector": det, "source": src, "target": k.split("|")[0], "quantity": k.split("|")[1],
                                     "point": pt, "ci_low": lo, "ci_high": hi})
        # the strategy inside each generator: how much does mixing eight strategies add once the generator is fixed?
        GENS = sorted(set(grp["generator"])); NEST = ["within_generator", "within_generator_and_strategy", "inflation", "between_term",
                                                     "weighting_term", "between_share", "generator_minus_strategy_inflation"]
        for det in ["tfidf", "tfidf+grounded"]:
            p = {t: z[f"{det}|{t}"] for t in H}
            def nested(rows, p=p):
                out = {}
                for c, ts in CAT.items():
                    acc = {k: [] for k in NEST}
                    for t in ts:
                        gg, ss, yy, pp = grp["generator"][rows], grp["strategy"][rows], y[t][rows], p[t][rows]
                        d = [mixing_decomposition(yy[gg == G], pp[gg == G], ss[gg == G]) for G in GENS]
                        acc["within_generator"].append(np.mean([x["mixed"] for x in d]))
                        for k, src_k in [("within_generator_and_strategy", "within_mean"), ("inflation", "inflation"),
                                         ("between_term", "between_term"), ("weighting_term", "weighting_term"), ("between_share", "between_share")]:
                            acc[k].append(np.nanmean([x[src_k] for x in d]))
                        acc["generator_minus_strategy_inflation"].append(
                            mixing_decomposition(yy, pp, gg)["inflation"] - mixing_decomposition(yy, pp, ss)["inflation"])
                    out.update({f"{c}|{k}": float(np.mean(v)) for k, v in acc.items()})
                return out
            ci = bootstrap(nested, vid, a.n_boot, 42, lambda it: tqdm(it, desc=f"A {det}, strategy inside generator"))
            for k, (pt, lo, hi) in ci.items():
                rows_out.append({"detector": det, "source": "strategy inside generator", "target": k.split("|")[0],
                                 "quantity": k.split("|")[1], "point": pt, "ci_low": lo, "ci_high": hi})
        R = pd.DataFrame(rows_out); R.to_csv(OUT / "halt_decomposition.csv", index=False)
        chk = R[R.source != "strategy inside generator"].pivot_table(index=["detector", "source", "target"], columns="quantity", values="point")
        assert np.allclose(chk.inflation, chk.between_term + chk.weighting_term, atol=1e-9), "identity failed"
        for det in ["tfidf", "tfidf+grounded"]:
            for src in grp:
                s = R[(R.detector == det) & (R.source == src) & R.target.isin(CAT)]
                print(f"\n=== A. {det}, source = {src}: point [95% interval over videos] ===")
                print(pd.DataFrame({c: {k: fmt(s[(s.target == c) & (s.quantity == k)].iloc[0]) for k in TERMS[:6]} for c in CAT}).to_string())
        print("\nIn every row above, inflation = between_term + weighting_term exactly.")
        for det in ["tfidf", "tfidf+grounded"]:
            s = R[(R.detector == det) & (R.source == "strategy inside generator")]
            print(f"\n=== A. {det}, strategy inside each generator (mean of the three generators): point [95% interval over videos] ===")
            print(pd.DataFrame({c: {k: fmt(s[(s.target == c) & (s.quantity == k)].iloc[0]) for k in NEST} for c in CAT}).to_string())
        print("\nwithin_generator_and_strategy is the AUC inside each generator x strategy cell (cells with one class are skipped).")
        print("generator_minus_strategy_inflation compares the two inflations measured over all test reports.")
elif a.labels or a.pred_dir:
    print("A skipped: give both --labels and --pred-dir.")

# ============================================================ B. RAGTruth by task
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
    T = ["baseless", "conflict", "any"]; GEN = sorted(df.model.unique()); TASKS = sorted(df.task_type.unique())
    gm = df.model.to_numpy(); tr_p = (df.split == "train").to_numpy(); te = np.where(~tr_p)[0]
    VEC = dict(max_features=20000, ngram_range=(1, 2), min_df=5, sublinear_tf=True, strip_accents="unicode")

    def fit(tr):
        v = TfidfVectorizer(**VEC).fit(df.response[tr]); Xtr, Xte = v.transform(df.response[tr]), v.transform(df.response.iloc[te])
        return {t: LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42).fit(Xtr, df[t].to_numpy()[tr]).predict_proba(Xte)[:, 1] for t in T}

    P = {"all": fit(tr_p)}
    for g in tqdm(GEN, desc="B RAGTruth: leave-one-generator-out fits"):
        P[g] = fit((gm != g) & tr_p)
    yT = {t: df[t].to_numpy()[te] for t in T}; gT, kT, sT = gm[te], df.task_type.to_numpy()[te], df.source_id.to_numpy()[te]
    # score of the model that did not see each response's generator
    U = {t: np.select([gT == g for g in GEN], [P[g][t] for g in GEN]) for t in T}
    SCOPE = {"all tasks": np.ones(len(te), bool), **{k: kT == k for k in TASKS}}

    def stats(rows):
        out = {}
        for name, m in SCOPE.items():
            rr = rows[m[rows]]
            for t in T:
                d = mixing_decomposition(yT[t][rr], P["all"][t][rr], gT[rr])
                un = within_auc(yT[t][rr], U[t][rr], gT[rr])["mean"]
                k = f"{name}|{t}|"
                out[k + "mixed"] = d["mixed"]; out[k + "seen"] = d["within_mean"]; out[k + "unseen"] = un
                out[k + "inflation"] = d["inflation"]; out[k + "between_term"] = d["between_term"]
                out[k + "weighting_term"] = d["weighting_term"]; out[k + "between_share"] = d["between_share"]
                out[k + "loss"] = d["within_mean"] - un; out[k + "loss_mixed_comparison"] = d["mixed"] - un
        return out

    ci = bootstrap(stats, sT, a.n_boot, 42, lambda it: tqdm(it, desc="B RAGTruth: bootstrap over prompts"))
    R = pd.DataFrame([dict(zip(["task", "target", "quantity"], k.split("|")), point=v[0], ci_low=v[1], ci_high=v[2]) for k, v in ci.items()])
    cnt = pd.DataFrame([{"task": name, "target": t, "n": int(m.sum()), "positives": int(yT[t][m].sum())} for name, m in SCOPE.items() for t in T])
    R = R.merge(cnt, on=["task", "target"]); R.to_csv(OUT / "ragtruth_by_task.csv", index=False)
    cell = [{"task": k, "generator": g, "target": t, "n": int(((kT == k) & (gT == g)).sum()),
             "positives": int(yT[t][(kT == k) & (gT == g)].sum()),
             "auc_seen": auc(yT[t][(kT == k) & (gT == g)], P["all"][t][(kT == k) & (gT == g)]),
             "auc_unseen": auc(yT[t][(kT == k) & (gT == g)], U[t][(kT == k) & (gT == g)])} for k in TASKS for g in GEN for t in T]
    pd.DataFrame(cell).to_csv(OUT / "ragtruth_task_generator.csv", index=False)
    show = ["mixed", "seen", "unseen", "inflation", "between_term", "weighting_term", "loss", "loss_mixed_comparison"]
    for t in T:
        s2 = R[R.target == t]
        print(f"\n=== B. RAGTruth, {t}: point [95% interval over prompts] ===")
        tab = pd.DataFrame({name: {q: fmt(s2[(s2.task == name) & (s2.quantity == q)].iloc[0]) for q in show} for name in SCOPE})
        tab.loc["responses / positives"] = [f"{int(m.sum())} / {int(yT[t][m].sum())}" for m in SCOPE.values()]
        print(tab.to_string())
    print("\nCheck: the 'all tasks' column for baseless must match step 36 (mixed 0.777, seen 0.700, unseen 0.716).")

print(f"\nSaved results in {OUT}")
