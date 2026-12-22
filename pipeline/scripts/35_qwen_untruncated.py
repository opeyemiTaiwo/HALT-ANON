#!/usr/bin/env python3
"""
Step 35 - the fixed external judge WITHOUT the character caps. GPU (A100).

Step 19 had Qwen3.8-27B label a crossed sample (2,419 reports) plus the
human-validated reports, with the panel's caps: reference 1,500 characters,
report 3,000. This step relabels the SAME reports with the judge reading the
whole reference and the whole report, so the fixed-judge analysis (step 23)
can be repeated on labels that are not affected by truncation.

  * Same model, rubric and greedy decoding as step 19.
  * A report that fitted under both caps in step 19 had an identical prompt,
    so its step-19 verdict is copied (column reused = 1), not recomputed.
  * Every other report is judged again in full. For memory, a report is cut
    only above --max-rep characters (default 48,000) or if its prompt exceeds
    --max-tokens; such rows are flagged (still_cut = 1) and counted.

    pip install "transformers>=4.48" accelerate bitsandbytes
    python3 35_qwen_untruncated.py --model Qwen/Qwen3.8-27B --load-4bit \
        --labels benchmark_labels.csv.gz --prior rebuttal/qwen_crossed_raw.csv \
        --out rebuttal/qwen_untruncated_raw.csv

Resumable: verdicts are appended after every batch and rows already scored
are skipped, so a Colab disconnect loses at most one batch. --limit 12 is a
smoke test. --dry-run prints the plan and stops before loading the model.
Then: python3 23_rebuttal_qwen.py --qwen rebuttal/qwen_untruncated_raw.csv ...
"""
import argparse, json, os, re
import numpy as np, pandas as pd
from tqdm.auto import tqdm

H = ["H1", "H2", "H3", "H4", "H5", "H6"]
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
ap.add_argument("--model", default="Qwen/Qwen3.8-27B")
ap.add_argument("--labels", required=True)
ap.add_argument("--prior", required=True, help="qwen_crossed_raw.csv from step 19: defines the sample and supplies reusable verdicts")
ap.add_argument("--out", required=True)
ap.add_argument("--batch", type=int, default=2)
ap.add_argument("--load-4bit", action="store_true")
ap.add_argument("--old-ref", type=int, default=1500); ap.add_argument("--old-rep", type=int, default=3000)
ap.add_argument("--max-rep", type=int, default=48000, help="memory guard, in characters")
ap.add_argument("--max-tokens", type=int, default=16000, help="memory guard, in prompt tokens")
ap.add_argument("--limit", type=int, default=0, help="smoke test: judge only this many reports")
ap.add_argument("--dry-run", action="store_true")
args = ap.parse_args()
for banned in ("claude", "gpt", "gemini"):
    if banned in args.model.lower():
        raise SystemExit("ABORT: the judge must not be one of the three source LLMs.")

df = pd.read_csv(args.labels)
df["model_output"] = df.model_output.fillna(""); df["ground_truth"] = df.ground_truth.fillna("")
df["row"] = np.arange(len(df))
prior = pd.read_csv(args.prior).drop_duplicates("row")
s = prior.merge(df[["row", "model_output", "ground_truth"]], on="row", how="left", validate="one_to_one")
assert s.model_output.notna().all(), "a row of the prior file is not in the labels file"
s["rep_chars"] = s.model_output.str.len(); s["ref_chars"] = s.ground_truth.str.len()
fits = (s.rep_chars <= args.old_rep) & (s.ref_chars <= args.old_ref) & (s.parsed == 1)
cols = ["row", "sample", "video", "model", "technique", "parsed"] + [f"qwen_{h}" for h in H] + ["reply", "reused", "still_cut", "rep_chars", "rep_chars_used", "prompt_tokens"]

print(f"sample: {len(s)} reports ({s['sample'].value_counts().to_dict()})")
print(f"  verdict reused from step 19 (prompt identical): {int(fits.sum())}")
print(f"  to judge again in full: {int((~fits).sum())}  by generator: {s[~fits].model.value_counts().to_dict()}")
print(f"  of those, longer than --max-rep {args.max_rep:,} characters (will stay cut): {int((s[~fits].rep_chars > args.max_rep).sum())}")
print(f"  characters to read: {int(np.minimum(s[~fits].rep_chars, args.max_rep).sum()):,}")

done = set()
if os.path.exists(args.out):
    done = set(pd.read_csv(args.out).row); print(f"resuming: {len(done)} rows already in {args.out}")
reuse = s[fits & ~s.row.isin(done)]
if len(reuse) and not args.dry_run:
    r = reuse.assign(reused=1, still_cut=0, rep_chars_used=reuse.rep_chars, prompt_tokens=np.nan)[cols]
    r.to_csv(args.out, mode="a", header=not os.path.exists(args.out), index=False)
    print(f"copied {len(r)} reusable verdicts")
todo = s[~fits & ~s.row.isin(done)].sort_values("rep_chars").reset_index(drop=True)   # short first: fast progress, long ones last
if args.limit:
    todo = pd.concat([todo.iloc[:args.limit // 2], todo.iloc[len(todo) * 9 // 10:][:args.limit - args.limit // 2]])   # some short, some long
print(f"left to judge now: {len(todo)}")
if args.dry_run or todo.empty:
    raise SystemExit("dry run: stopping before the model is loaded" if args.dry_run else "nothing left to judge")

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
dt = torch.bfloat16 if dev == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
kw = dict(device_map="auto")
if args.load_4bit:
    from transformers import BitsAndBytesConfig
    kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                   bnb_4bit_compute_dtype=dt, bnb_4bit_use_double_quant=True)
else:
    kw["torch_dtype"] = dt
model = AutoModelForCausalLM.from_pretrained(args.model, **kw).eval()


def chat(ref, rep):
    msgs = [{"role": "user", "content": RUBRIC.format(ref=ref, rep=rep)}]
    try:   # Qwen3-family templates accept enable_thinking; others ignore the failure
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def prompt(r):
    """Whole reference and whole report; the report is shortened only if a memory guard is hit."""
    ref, rep = str(r.ground_truth), str(r.model_output)[:args.max_rep]
    while True:
        p = chat(ref, rep); n = len(tok(p).input_ids)
        if n <= args.max_tokens or len(rep) < 2000:
            return p, len(rep), n
        rep = rep[:int(len(rep) * args.max_tokens / n * 0.97)]


def parse(txt):
    m = re.search(r"\{[^{}]*\}", txt or "", re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0)); return {h: int(bool(int(d[h]))) for h in H}
    except Exception:
        return None


bar = tqdm(total=len(todo), desc="Qwen judging (untruncated)", unit="report")
n_ok = n_all = i = 0
while i < len(todo):
    b = args.batch if todo.rep_chars.iloc[min(i + args.batch, len(todo)) - 1] <= 12000 else 1   # long reports go one at a time
    chunk = todo.iloc[i:i + b]; i += b
    built = [prompt(r) for r in chunk.itertuples()]
    enc = tok([p for p, _, _ in built], return_tensors="pt", padding=True).to(dev)   # no truncation here: the guard above already fitted each prompt
    with torch.no_grad():
        gen = model.generate(**enc, max_new_tokens=64, do_sample=False, pad_token_id=tok.pad_token_id)
    recs = []
    for k, g in enumerate(gen):
        reply = tok.decode(g[enc["input_ids"].shape[1]:], skip_special_tokens=True)
        v = parse(reply); r = chunk.iloc[k]; used = built[k][1]
        recs.append({"row": r.row, "sample": r["sample"], "video": r.video, "model": r.model, "technique": r.technique,
                     "parsed": int(v is not None), **{f"qwen_{h}": (v[h] if v else np.nan) for h in H}, "reply": reply[:300],
                     "reused": 0, "still_cut": int(used < r.rep_chars), "rep_chars": r.rep_chars, "rep_chars_used": used,
                     "prompt_tokens": built[k][2]})
        n_ok += v is not None; n_all += 1
    pd.DataFrame(recs)[cols].to_csv(args.out, mode="a", header=not os.path.exists(args.out), index=False)
    del enc, gen
    if dev == "cuda":
        torch.cuda.empty_cache()
    bar.update(len(chunk)); bar.set_postfix(parsed=f"{n_ok}/{n_all}")
bar.close()
res = pd.read_csv(args.out)
print(f"\n{args.out}: {len(res)} rows, parsed {int(res.parsed.sum())}, reused {int(res.reused.sum())}, "
      f"judged in full {int(((res.reused == 0) & (res.still_cut == 0)).sum())}, still cut {int(res.still_cut.sum())}")
print("positive rate by generator (crossed sample):")
print(res[res["sample"] == "crossed"].groupby("model")[[f"qwen_{h}" for h in H]].mean().round(3))
