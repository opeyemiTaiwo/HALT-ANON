# Rerunning Part 7 with Qwen3.8-27B

Qwen2.5-32B is three generations behind. Qwen3.8-27B (Apache 2.0, released
13-14 August 2026) is roughly the same size, runs on one GPU, and is the
current open-weight generation, so a reviewer cannot call it dated.

Paste these into Colab in order.

## 1. Retire the Qwen2.5 run

```python
import os, shutil, glob
RETIRED = f'{OUT}/retired'
os.makedirs(RETIRED, exist_ok=True)
for f in glob.glob(f'{OUT}/llm_detector*.csv') + glob.glob(f'{OUT}/llm_32b*.csv'):
    dest = f'{RETIRED}/qwen25_' + os.path.basename(f)
    shutil.move(f, dest)
    print('retired ->', os.path.basename(dest))
```

Renamed with a `qwen25_` prefix so the old numbers stay available for
comparison. Nothing is deleted.

## 2. Check the GPU

```python
import torch
gb = torch.cuda.get_device_properties(0).total_memory / 1e9
print(torch.cuda.get_device_name(0), f'{gb:.0f} GB')
```

40 GB is comfortable for a 27B model in 4-bit (~15 GB).

## 3. Smoke test — about 10 minutes

```python
!python3 /content/10_llm_detector_local.py \
    --model Qwen/Qwen3.8-27B --load-4bit --batch 4 --n-per-fold 50 \
    --out "$OUT/qwen38_smoke.csv" --raw "$OUT/qwen38_smoke_raw.csv"
```

**Read the `positive rate per type` line.** Rates that vary across types mean
it is judging. All 0.00 means it is not, and there is no point continuing.

Qwen3.8 is a reasoning-oriented generation and may emit a thinking preamble
before the JSON. The parser takes the first `{...}` it finds, so that is
usually harmless, but check the `parsed n/n` count: anything well below the
total means the prompt needs a line telling it to answer with JSON only.

## 4. Full run — about an hour

```python
!python3 /content/10_llm_detector_local.py \
    --model Qwen/Qwen3.8-27B --load-4bit --batch 4 --n-per-fold 300 \
    --out "$OUT/llm_detector_results.csv" --raw "$OUT/llm_detector_raw.csv"
```

## 5. If the model name has moved

```python
from huggingface_hub import list_models
for m in list_models(author='Qwen', search='Qwen3.8', limit=20):
    print(m.id)
```

Take the dense 27B variant. `Qwen3.8-Flash-Next` is an MoE preview of the
Qwen4 architecture and is a different kind of model; the dense one keeps the
comparison closest to what the paper already reports.

## What to send back

`llm_detector_results.csv`. If the numbers differ much from Qwen2.5's
(fabrication -0.038, omission +0.040, ANY 0.723 to 0.709) that is itself worth
knowing: it would mean the flat degradation was specific to that model rather
than to being untrained.
