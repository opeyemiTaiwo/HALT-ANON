#!/usr/bin/env python3
"""
Step 13 - held-out GENERATION.

Leave-one-source-out withholds a model FAMILY: train on GPT and Gemini, test on
Claude. The deployment failure the paper is motivated by is different, and
narrower: the same family is updated to a new version. This tests that.

The previous-generation pilot (Claude Sonnet 4, GPT-4o, Gemini 2.0 Flash) ran
the identical eight-technique protocol on 19 videos, 15 of which also appear in
the main corpus. Training on current-generation reports of the other 792 videos
and testing on previous-generation reports of those 15 holds the task, the
videos and the label scheme fixed, so the only thing that changes between train
and test is the model generation.

    python3 13_cross_generation.py --pilot /path/to/HALLUCINATION_METRIC_V2

Writes: cross_generation_results.csv, pilot_labeled.csv

CAVEAT worth reporting alongside the numbers. The pilot has 360 usable reports
on 15 videos, so the estimate is noisy. And the judges differ across generations
as well as the generators, so this measures generator-plus-judge shift, not
generator shift alone. The prior study says the same of its own cross-generation
check.
"""
import argparse, os
import numpy as np, pandas as pd, warnings
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
warnings.filterwarnings('ignore')

H = ['H1', 'H2', 'H3', 'H4', 'H5', 'H6']
TARGETS = H + ['any_hallucination']
AXES = {'fabrication': ['H1', 'H5', 'H6'], 'omission': ['H3'],
        'distortion': ['H2', 'H4']}

ap = argparse.ArgumentParser()
ap.add_argument('--pilot', required=True,
                help='folder holding panel_raw_judge_labels.csv and all_triplets_cache.csv')
ap.add_argument('--labels', default=os.environ.get('HALLUBENCH_OUT', '.') + '/benchmark_labels.csv.gz')
ap.add_argument('--out', default=os.environ.get('HALLUBENCH_OUT', '.') + '/cross_generation_results.csv')
ap.add_argument('--n-boot', type=int, default=1000)
ap.add_argument('--seed', type=int, default=42)
args = ap.parse_args()

# ---------------------------------------------------------------- pilot labels
raw = pd.read_csv(os.path.join(args.pilot, 'panel_raw_judge_labels.csv'))
rep = pd.read_csv(os.path.join(args.pilot, 'all_triplets_cache.csv'))

n_self = int((raw.model == raw.judge).sum())
print(f'  self-judging rows in the pilot: {n_self}  (the protocol excludes them)')
raw = raw[raw.model != raw.judge]
raw[H] = raw[H].mask(raw[H] == -1)

# same conjunctive rule as the released labels: positive only if both judges agree
lab = raw.groupby(['model', 'technique', 'video'])[H].min(min_count=1).reset_index()
pilot = rep.merge(lab, on=['model', 'technique', 'video'], how='inner')
pilot['any_hallucination'] = pilot[H].max(axis=1)
pilot['model_output'] = pilot.model_output.fillna('')
pilot.to_csv(os.path.join(os.path.dirname(args.out), 'pilot_labeled.csv'), index=False)
print(f'  pilot: {len(pilot)} reports, {pilot.video.nunique()} videos, '
      f'{pilot.model.nunique()} source LLMs')

# ---------------------------------------------------------------- the split
cur = pd.read_csv(args.labels)
cur['model_output'] = cur.model_output.fillna('')
shared = sorted(set(pilot.video.astype(str)) & set(cur.video.astype(str)))
print(f'  videos shared with the main corpus: {len(shared)} of {pilot.video.nunique()}')

train = cur[~cur.video.astype(str).isin(shared)]
test = pilot[pilot.video.astype(str).isin(shared)]
assert not (set(train.video.astype(str)) & set(test.video.astype(str))), 'not video-disjoint'
print(f'  train {len(train):,} current-generation reports on {train.video.nunique()} videos')
print(f'  test  {len(test):,} previous-generation reports on {test.video.nunique()} videos')

vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=5,
                      sublinear_tf=True, strip_accents='unicode').fit(train.model_output)
Xtr, Xte = vec.transform(train.model_output), vec.transform(test.model_output)

rng = np.random.default_rng(args.seed)
rows = []
for t in TARGETS:
    ytr, yte = train[t].to_numpy(), test[t].to_numpy()
    if len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
        print(f'  {t}: skipped, single class in test ({yte.mean():.0%} positive)')
        continue
    clf = LogisticRegression(max_iter=2000, class_weight='balanced',
                             random_state=args.seed).fit(Xtr, ytr)
    p = clf.predict_proba(Xte)[:, 1]
    boot = []
    for _ in range(args.n_boot):
        i = rng.choice(len(yte), len(yte), replace=True)
        if len(np.unique(yte[i])) > 1:
            boot.append(roc_auc_score(yte[i], p[i]))
    lo, hi = np.percentile(boot, [2.5, 97.5]) if boot else (np.nan, np.nan)
    rows.append({'features': 'tfidf', 'split': 'heldout_generation', 'target': t,
                 'auc': roc_auc_score(yte, p), 'ci_low': lo, 'ci_high': hi,
                 'n': len(yte), 'pos_rate': float(yte.mean())})

res = pd.DataFrame(rows)
res.to_csv(args.out, index=False)
print()
print(res.set_index('target')[['auc', 'ci_low', 'ci_high', 'n', 'pos_rate']].round(3).to_string())
print()
r = res.set_index('target').auc
for a, ts in AXES.items():
    have = [t for t in ts if t in r.index]
    if have:
        print(f'  {a:12s} {r[have].mean():.3f}')
print()
print('  Compare against the same detector under leave-one-source-out and under')
print('  the standard split (Table 2 and Appendix B). If the ordering inverts the')
print('  same way, the effect is not specific to a change of model family.')
print('\nwrote ->', args.out)
