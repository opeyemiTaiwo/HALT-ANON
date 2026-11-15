#!/usr/bin/env python3
"""
Step 19 - a fixed external judge on a crossed sample (AiSX W1/Q1). GPU.

Every report in the sample is labelled by the SAME model, Qwen3.8-27B, which
is outside the three families that wrote and judged the corpus. The sample is
crossed: for each video one prompting strategy is chosen (balanced across the
eight), and the reports of ALL THREE source LLMs for that video and strategy
are scored. Holding out a source therefore changes the writer but never the
judge. The 130 human-validated reports are added so Qwen can be compared with
the human raters.

Same rubric, same character caps (reference 1,500, report 3,000) and same
decoding as 10_llm_detector_local.py, so the verdicts are comparable to the
prompted-detector numbers in the paper.

    pip install "transformers>=4.48" accelerate bitsandbytes
    python3 19_qwen_crossed.py --model Qwen/Qwen3.8-27B --load-4bit \
        --labels benchmark_labels.csv.gz --rater-panel Rater-A-scores-807.xlsx \
        --out rebuttal/qwen_crossed_raw.csv

Resumable: verdicts are appended every batch and rows already scored are
skipped, so a Colab disconnect loses at most one batch. --n-videos 20 is a
smoke test of about five minutes.
"""
import argparse, json, os, re
import numpy as np, pandas as pd, torch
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
ap.add_argument("--rater-panel", default=None, help="any of the 130-report rater files (Rater-A-scores-807.xlsx), to add the human-validated reports")
ap.add_argument("--out", required=True)
ap.add_argument("--n-videos", type=int, default=807)
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--load-4bit", action="store_true")
ap.add_argument("--max-ref", type=int, default=1500)
ap.add_argument("--max-rep", type=int, default=3000)
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()
for banned in ("claude", "gpt", "gemini"):
    if banned in args.model.lower():
        raise SystemExit("ABORT: the judge must not be one of the three source LLMs.")

df = pd.read_csv(args.labels)
df["model_output"] = df.model_output.fillna(""); df["ground_truth"] = df.ground_truth.fillna("")
df["row"] = np.arange(len(df))

# ---- crossed sample: one strategy per video, balanced, all three sources
rng = np.random.default_rng(args.seed)
techs = sorted(df.technique.unique())
vids = (df[["video", "crime_type"]].drop_duplicates().sort_values("video")
        .sample(frac=1, random_state=args.seed))
if args.n_videos < len(vids):
    vids = vids.iloc[:args.n_videos]
vids = vids.sort_values(["crime_type", "video"])        # round-robin below balances strategies within crime type
vids = vids.assign(technique=[techs[i % len(techs)] for i in range(len(vids))])
cross = df.merge(vids[["video", "technique"]], on=["video", "technique"])
cross = cross.assign(sample="crossed")
parts = [cross]
if args.rater_panel:
    gold = pd.read_excel(args.rater_panel)[["model", "technique", "video"]]
    g = df.merge(gold, on=["model", "technique", "video"]).assign(sample="human_subset")
    parts.append(g[~g.row.isin(cross.row)])
todo = pd.concat(parts, ignore_index=True)
print(f"crossed: {len(cross)} reports on {cross.video.nunique()} videos "
      f"({cross.model.value_counts().to_dict()}); human-subset extras: {len(todo) - len(cross)}")

done = set()
if os.path.exists(args.out):
    done = set(pd.read_csv(args.out).row)
    print(f"resuming: {len(done)} already scored")
todo = todo[~todo.row.isin(done)]
if todo.empty:
    raise SystemExit("nothing left to score")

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


def prompt(r):
    msgs = [{"role": "user", "content": RUBRIC.format(ref=str(r.ground_truth)[:args.max_ref],
                                                      rep=str(r.model_output)[:args.max_rep])}]
    try:   # Qwen3-family templates accept enable_thinking; others ignore the failure
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def parse(txt):
    m = re.search(r"\{[^{}]*\}", txt or "", re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0)); return {h: int(bool(int(d[h]))) for h in H}
    except Exception:
        return None


bar = tqdm(range(0, len(todo), args.batch), desc="Qwen judging", unit="batch")
n_ok = n_all = 0
for s in bar:
    chunk = todo.iloc[s:s + args.batch]
    enc = tok([prompt(r) for r in chunk.itertuples()], return_tensors="pt", padding=True,
              truncation=True, max_length=4096).to(dev)
    with torch.no_grad():
        gen = model.generate(**enc, max_new_tokens=64, do_sample=False, pad_token_id=tok.pad_token_id)
    recs = []
    for k, g in enumerate(gen):
        reply = tok.decode(g[enc["input_ids"].shape[1]:], skip_special_tokens=True)
        v = parse(reply); r = chunk.iloc[k]
        recs.append({"row": r.row, "sample": r["sample"], "video": r.video, "model": r.model,
                     "technique": r.technique, "parsed": int(v is not None),
                     **{f"qwen_{h}": (v[h] if v else np.nan) for h in H}, "reply": reply[:300]})
        n_ok += v is not None; n_all += 1
    pd.DataFrame(recs).to_csv(args.out, mode="a", header=not os.path.exists(args.out), index=False)
    bar.set_postfix(parsed=f"{n_ok}/{n_all}")
bar.close()
res = pd.read_csv(args.out)
print(f"\nscored {len(res)} rows, parsed {int(res.parsed.sum())}")
print("positive rate by source (crossed sample):")
print(res[res["sample"] == "crossed"].groupby("model")[[f"qwen_{h}" for h in H]].mean().round(3))
