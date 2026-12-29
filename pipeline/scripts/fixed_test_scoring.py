#!/usr/bin/env python3
"""
fixed_test_scoring - score a detector without crediting it for the source of the text.

A hallucination detector is usually scored with one AUC over text written by
several sources (for example several LLMs, or several prompting strategies).
When the sources hallucinate at different rates, that mixed AUC rewards a
detector for ranking one source above another. The functions below separate
that part from the detector's ability to rank texts of the same source, and
compare a detector that saw a source in training with one that did not on
the same texts.

They need only NumPy and SciPy, and they take plain arrays:

    y       0/1 labels, one per text
    score   detector scores, one per text (higher = more likely positive)
    group   the source of each text (any hashable values)

Functions

    auc(y, score)
        Area under the ROC curve, ties counted as one half. NaN if one class is absent.

    within_auc(y, score, group)
        AUC inside each source, and their unweighted mean (sources with one class are skipped).

    mixing_decomposition(y, score, group)
        Exact split of the mixed AUC. Every positive-negative pair of texts is either
        from one source (within) or from two sources (between). With W the share of
        between pairs,

            mixed = within_pairs + W * (between_pairs - within_pairs)

        and therefore

            inflation = mixed - within_mean
                      = W * (between_pairs - within_pairs)      "between_term"
                      + (within_pairs - within_mean)            "weighting_term"

        The between term is what the detector gains from ranking sources against each
        other. The weighting term appears only because the mixed AUC weights each
        source by its number of pairs, whereas within_mean weights sources equally.

    fixed_test(y, score_seen, score_unseen, group)
        Scores two detectors on the same texts: one trained with the texts' source and
        one trained without it. score_unseen[i] must come from the model that did not
        see the source of text i. Returns the mixed AUC of the seen model, the
        within-source AUC of both, the inflation and the loss (seen - unseen).

    bootstrap(fn, cluster, n_boot=1000, seed=42)
        Percentile intervals for any of the above, resampling whole clusters
        (for example videos or prompts) so that texts of one cluster stay together.

Example

    from fixed_test_scoring import fixed_test, mixing_decomposition, bootstrap
    r = fixed_test(y, p_seen, p_unseen, generator)
    d = mixing_decomposition(y, p_seen, generator)
    ci = bootstrap(lambda rows: fixed_test(y[rows], p_seen[rows], p_unseen[rows], generator[rows]), cluster=video)

Run "python3 fixed_test_scoring.py" to check the identities above on random numbers.
"""
import numpy as np
from scipy.stats import rankdata


def auc(y, score):
    y = np.asarray(y).astype(bool); score = np.asarray(score, float)
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    return (rankdata(score)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def _wins(pos, neg_sorted):
    """Number of (positive, negative) pairs the positive wins, ties counted as one half."""
    lo = np.searchsorted(neg_sorted, pos, "left"); hi = np.searchsorted(neg_sorted, pos, "right")
    return lo.sum() + 0.5 * (hi - lo).sum()


def within_auc(y, score, group):
    y = np.asarray(y); score = np.asarray(score, float); group = np.asarray(group)
    per = {g: auc(y[group == g], score[group == g]) for g in np.unique(group)}
    v = np.array(list(per.values()), float)
    return {"per_group": per, "mean": np.nan if np.isnan(v).all() else float(np.nanmean(v))}


def mixing_decomposition(y, score, group):
    y = np.asarray(y).astype(bool); score = np.asarray(score, float); group = np.asarray(group)
    gs = np.unique(group)
    pos = {g: score[(group == g) & y] for g in gs}
    neg = {g: np.sort(score[(group == g) & ~y]) for g in gs}
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return {k: np.nan for k in ["mixed", "within_mean", "within_pairs", "between_pairs", "between_share",
                                    "inflation", "between_term", "weighting_term"]}
    w_pairs = sum(len(pos[g]) * len(neg[g]) for g in gs); b_pairs = n1 * n0 - w_pairs
    w_wins = sum(_wins(pos[g], neg[g]) for g in gs)
    b_wins = sum(_wins(pos[g], neg[h]) for g in gs for h in gs if g != h)
    mixed = (w_wins + b_wins) / (n1 * n0)
    within_pairs = w_wins / w_pairs if w_pairs else np.nan
    between_pairs = b_wins / b_pairs if b_pairs else np.nan
    share = b_pairs / (n1 * n0)
    wm = within_auc(y, score, group)["mean"]
    return {"mixed": mixed, "within_mean": wm, "within_pairs": within_pairs, "between_pairs": between_pairs,
            "between_share": share, "inflation": mixed - wm,
            "between_term": share * (between_pairs - within_pairs) if b_pairs and w_pairs else np.nan,
            "weighting_term": within_pairs - wm}


def fixed_test(y, score_seen, score_unseen, group):
    seen = within_auc(y, score_seen, group); unseen = within_auc(y, score_unseen, group)
    mixed = auc(y, score_seen)
    return {"mixed": mixed, "seen": seen["mean"], "unseen": unseen["mean"],
            "inflation": mixed - seen["mean"], "loss": seen["mean"] - unseen["mean"],
            "loss_per_group": {g: seen["per_group"][g] - unseen["per_group"][g] for g in seen["per_group"]}}


def bootstrap(fn, cluster, n_boot=1000, seed=42, progress=None):
    """fn(rows) -> dict of numbers. Returns {key: (point, low, high)} with 95% percentile intervals."""
    cluster = np.asarray(cluster); o = np.argsort(cluster, kind="stable")
    u, st = np.unique(cluster[o], return_index=True); rows_of = dict(zip(u, np.split(o, st[1:])))
    flat = lambda d: {k: v for k, v in d.items() if np.isscalar(v)}
    point = flat(fn(np.arange(len(cluster)))); rng = np.random.default_rng(seed); rec = {k: [] for k in point}
    it = range(n_boot) if progress is None else progress(range(n_boot))
    for _ in it:
        r = flat(fn(np.concatenate([rows_of[c] for c in rng.choice(u, len(u))])))
        for k in rec:
            rec[k].append(r.get(k, np.nan))
    return {k: (point[k], float(np.nanpercentile(rec[k], 2.5)), float(np.nanpercentile(rec[k], 97.5))) for k in point}


if __name__ == "__main__":
    # self-check on random numbers: these are not results, they only verify the identities in the docstring
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0); n = 3000
    g = rng.integers(0, 4, n); y = (rng.random(n) < np.array([.2, .4, .6, .8])[g]).astype(int)
    s = np.round(rng.normal(y + 0.5 * g, 1.5), 1)          # rounding creates ties on purpose
    d = mixing_decomposition(y, s, g)
    assert abs(d["mixed"] - roc_auc_score(y, s)) < 1e-12
    assert abs(d["mixed"] - (d["within_pairs"] + d["between_share"] * (d["between_pairs"] - d["within_pairs"]))) < 1e-12
    assert abs(d["inflation"] - (d["between_term"] + d["weighting_term"])) < 1e-12
    assert all(abs(within_auc(y, s, g)["per_group"][k] - roc_auc_score(y[g == k], s[g == k])) < 1e-12 for k in range(4))
    f = fixed_test(y, s, s, g); assert abs(f["loss"]) < 1e-12 and abs(f["inflation"] - d["inflation"]) < 1e-12
    print("self-check passed: the mixed AUC equals scikit-learn's, and both identities hold exactly")
