# Running the prompted-LLM detector on your Mac

M4 Pro, 48 GB. Everything below runs offline once the model is pulled, so the
corpus never leaves the machine.

## 1. Install Ollama

```bash
brew install ollama
ollama serve          # leave this running in its own terminal
```

## 2. Pull the model  (one time, ~17 GB)

```bash
ollama pull qwen3.6:27b
```

Qwen3.6-27B is a dense 27B under Apache-2.0 that scores 77.2% on SWE-bench
Verified. It fits comfortably in 48 GB at 4-bit and is not one of the three
models that wrote or judged the corpus, which is what makes it usable here.

If the pull is slow or the name has moved on, `ollama list` after
`ollama pull qwen3:32b` is a fine substitute.

## 3. Python side

```bash
pip install openai pandas scikit-learn tqdm
```

## 4. Point it at the data

You need `benchmark_labels.csv.gz` locally — download it from the artifact
repository, or copy it out of Google Drive.

```bash
export HALLUBENCH_OUT=/path/to/folder/holding/benchmark_labels.csv.gz
```

## 5. Smoke test first  (~20 min)

```bash
python3 12_llm_detector_api.py --local --n-per-fold 20
```

Read the `positive rate per type` line it prints for each condition. If every
type shows 0.00 or 1.00 the model is not discriminating and there is no point
scaling up — the script warns you explicitly when that happens.

## 6. Full run

```bash
python3 12_llm_detector_api.py --local --n-per-fold 100
```

About 2 hours at roughly 10–15 s per report. 100 per fold is enough for the
AUCs at the precision the paper reports. Use `--n-per-fold 300` for a tighter
estimate and expect around 6 hours, which is an overnight job.

Each condition is saved as it finishes and skipped on a rerun, so closing the
laptop costs only the condition in flight.

## What to send back

`llm_detector_api_results.csv` and `llm_detector_api_raw.csv`.

## If you would rather not run it locally

```bash
export OPENROUTER_API_KEY=sk-or-...
python3 12_llm_detector_api.py --model deepseek/deepseek-v4 --n-per-fold 300
```

A few dollars, a few minutes. DeepSeek V4 is frontier-class and independent of
Claude, GPT and Gemini, though note it has been publicly accused of training on
Claude outputs, which a reviewer could raise as an independence question.
GLM-5.3 avoids that argument.
