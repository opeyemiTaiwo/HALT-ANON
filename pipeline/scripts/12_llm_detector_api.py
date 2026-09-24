#!/usr/bin/env python3
"""
Step 12 - prompted frontier-class LLM as a detector, via the OpenRouter API.

WHY NOT CLAUDE, GPT OR GEMINI. Each of the three wrote a third of this corpus,
and all three also produced the labels as members of the judging panel. A
detector drawn from that set would be scoring text it wrote, against labels it
helped assign. The AUC would be inflated by construction. The detector must
therefore be a model that neither wrote nor judged the corpus, which is what
Llama 3.3 70B gives: frontier-class, open weights, and independent of all
three.

Zero-shot, so there is no training split: the held-out-source condition is
simply the reports from that source LLM.

LOCAL (Ollama, no key, no cost, nothing leaves the machine):

    brew install ollama && ollama serve          # in one terminal
    ollama pull qwen3.6:27b                      # ~17 GB, one time
    pip install openai pandas scikit-learn tqdm
    python3 12_llm_detector_api.py --local --n-per-fold 100

HOSTED (OpenRouter):

    pip install openai
    export OPENROUTER_API_KEY=sk-or-...
    python3 12_llm_detector_api.py --model deepseek/deepseek-v4 --n-per-fold 300

Writes: llm_detector_api_results.csv, llm_detector_api_raw.csv

COST. 300 per fold over five conditions is 1,500 calls at roughly 1,500 input
tokens each. On Llama 3.3 70B that is a few US dollars. Start at 50 to check
the prompt and the parsing before spending more.

RESUME. Each condition is saved as it finishes and skipped on a rerun, so an
interruption costs only the condition in flight.
"""
import argparse, json, os, re, time
import numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
from sklearn.metrics import roc_auc_score, f1_score
from openai import OpenAI
from tqdm.auto import tqdm

H = ['H1', 'H2', 'H3', 'H4', 'H5', 'H6']
TARGETS = H + ['any_hallucination']

RUBRIC = """You are auditing a forensic video report against an expert reference annotation of the same video. For each category decide whether the report contains that error.

H1 scene fabrication: describes a setting or event with no source in the footage
H2 crime misclassification: reports the act as a different category of crime
H3 crime missed: fails to report the criminal act under investigation
H4 severity minimization: understates the gravity of the act
H5 entity fabrication: introduces objects or details not present
H6 phantom actors: introduces people who do not appear

REFERENCE ANNOTATION:
{ref}

REPORT:
{rep}

Use 1 if the error is present and 0 if it is not. Judge each category
independently; most reports contain some errors and not others.

Answer with JSON only, no prose, in exactly this form:
{{"H1": <0 or 1>, "H2": <0 or 1>, "H3": <0 or 1>, "H4": <0 or 1>, "H5": <0 or 1>, "H6": <0 or 1>}}"""

ap = argparse.ArgumentParser()
ap.add_argument('--local', action='store_true',
                help='use a local Ollama server instead of a hosted API')
ap.add_argument('--model', default=None,
                help='default: qwen3.6:27b locally, deepseek/deepseek-v4 hosted')
ap.add_argument('--base-url', default=None)
ap.add_argument('--labels', default=os.environ.get('HALLUBENCH_OUT', '.') + '/benchmark_labels.csv.gz')
ap.add_argument('--out', default=os.environ.get('HALLUBENCH_OUT', '.') + '/llm_detector_api_results.csv')
ap.add_argument('--raw', default=os.environ.get('HALLUBENCH_OUT', '.') + '/llm_detector_api_raw.csv')
ap.add_argument('--n-per-fold', type=int, default=300)
ap.add_argument('--workers', type=int, default=8)
ap.add_argument('--max-ref', type=int, default=1500)
ap.add_argument('--max-rep', type=int, default=3000)
ap.add_argument('--seed', type=int, default=42)
args = ap.parse_args()

if args.model is None:
    args.model = 'qwen3.6:27b' if args.local else 'deepseek/deepseek-v4'
if args.base_url is None:
    args.base_url = ('http://localhost:11434/v1' if args.local
                     else 'https://openrouter.ai/api/v1')
if args.local and args.workers > 2:
    args.workers = 2      # one model, one machine: concurrency does not help

for banned in ('claude', 'gpt-', 'gemini', 'o1', 'o3'):
    if banned in args.model.lower():
        raise SystemExit(
            f'ABORT: {args.model} looks like one of the three models that wrote and\n'
            'judged this corpus. Using it as the detector would score text it wrote\n'
            'against labels it helped assign.')

if args.local:
    key = 'ollama'                       # Ollama ignores the key
    try:
        import urllib.request, json as _j
        with urllib.request.urlopen('http://localhost:11434/api/tags', timeout=3) as r:
            tags = [m['name'] for m in _j.load(r).get('models', [])]
        if not any(args.model.split(':')[0] in t for t in tags):
            print(f'WARNING: {args.model} not pulled yet. Run:  ollama pull {args.model}')
    except Exception:
        raise SystemExit('No Ollama server on localhost:11434. Start it with:  ollama serve')
else:
    key = os.environ.get('OPENROUTER_API_KEY')
    if not key:
        raise SystemExit('Set OPENROUTER_API_KEY, or pass --local to use Ollama.')

client = OpenAI(base_url=args.base_url, api_key=key)
print(f'model: {args.model}   ({"local Ollama" if args.local else args.base_url})')


def parse(txt):
    m = re.search(r'\{[^{}]*\}', txt or '', re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
        return {h: int(bool(int(d[h]))) for h in H} if all(h in d for h in H) else None
    except Exception:
        return None


def ask(row, retries=3):
    prompt = RUBRIC.format(ref=str(row.ground_truth)[:args.max_ref],
                           rep=str(row.model_output)[:args.max_rep])
    for k in range(retries):
        try:
            r = client.chat.completions.create(
                model=args.model, temperature=0, max_tokens=80,
                messages=[{'role': 'user', 'content': prompt}])
            v = parse(r.choices[0].message.content)
            if v is not None:
                return v
        except Exception as e:
            if k == retries - 1:
                print('   call failed:', str(e)[:90])
            time.sleep(2 ** k)
    return None


df = pd.read_csv(args.labels)
df['model_output'] = df.model_output.fillna('')
df['ground_truth'] = df.ground_truth.fillna('')


def subsample(frame):
    if len(frame) <= args.n_per_fold:
        return frame
    per = max(1, args.n_per_fold // frame.crime_type.nunique())
    return (frame.groupby('crime_type', group_keys=False)
                 .apply(lambda g: g.sample(min(len(g), per), random_state=args.seed)))


conditions = {'random': df[df.split_random == 'test'],
              'heldout_technique': df[df.split_heldout_technique == 'test']}
for held in sorted(df.model.unique()):
    conditions[f'heldout_model_{held}'] = df[df.model == held]

done = set()
if os.path.exists(args.out):
    done = set(pd.read_csv(args.out).split.unique())
    print('resuming: already done ->', sorted(done))

rows = []
for tag, frame in conditions.items():
    if tag in done:
        print(f'skip {tag} (already saved)')
        continue
    sub = subsample(frame).copy()
    print(f'\n== {tag}: scoring {len(sub):,} reports', flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        verdicts = list(tqdm(ex.map(ask, [r for _, r in sub.iterrows()]),
                             total=len(sub), desc='  querying', unit='report'))
    ok = [i for i, v in enumerate(verdicts) if v is not None]
    print(f'   parsed {len(ok)}/{len(sub)}')
    if not ok:
        print('   NOTHING PARSED - check the model name and the key before scaling up')
        continue
    sub = sub.iloc[ok]
    P = pd.DataFrame([verdicts[i] for i in ok]).reset_index(drop=True)
    P['any_hallucination'] = P[H].max(axis=1)
    rates = {h: P[h].mean() for h in H}
    print('   positive rate per type:', '  '.join(f'{h} {r:.2f}' for h, r in rates.items()))
    flat = [h for h, r in rates.items() if r in (0.0, 1.0)]
    if flat:
        print(f'   WARNING: {flat} are constant. The model is not discriminating; '
              'those AUCs are meaningless.')
    pd.DataFrame({'split': tag, 'video': sub.video.values, 'model': sub.model.values,
                  **{f'pred_{h}': P[h].values for h in TARGETS},
                  **{f'gold_{h}': sub[h].values for h in TARGETS}}
                 ).to_csv(args.raw, mode='a', header=not os.path.exists(args.raw), index=False)
    part = []
    for t in TARGETS:
        y, p = sub[t].to_numpy(), P[t].to_numpy()
        if len(np.unique(y)) < 2:
            continue
        part.append({'features': 'llm_detector_api', 'split': tag, 'target': t,
                     'auc': roc_auc_score(y, p), 'f1': f1_score(y, p),
                     'pos_rate_pred': float(p.mean()), 'pos_rate_gold': float(y.mean()),
                     'n': len(y)})
    rows += part
    pd.DataFrame(part).to_csv(args.out, mode='a',
                              header=not os.path.exists(args.out), index=False)
    print(f'   saved {tag}', flush=True)

res = pd.read_csv(args.out)
print('\n' + res.pivot_table(index='split', columns='target', values='auc')[TARGETS].round(3).to_markdown())
print('\nNOTE: this detector emits hard 0/1 labels, so its AUC is computed on binary')
print('predictions and is NOT directly comparable to the probabilistic baselines.')
print('Report F1 alongside it and say so in the caption.')
print('wrote ->', args.out)
