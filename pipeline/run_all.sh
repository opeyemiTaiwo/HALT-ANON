#!/usr/bin/env bash
# One command for HALT's CPU results.
#
#   ./run_all.sh            reproduce the paper's checks from the released benchmark
#                           (results/benchmark_labels.csv.gz + data/), no other inputs:
#                           integrity checks (28), mitigation (29), FaithBench (30)
#   ./run_all.sh --rebuild  also rebuild the benchmark and baselines from the raw files
#                           (steps 00 to 05); set HALLUBENCH_RAW first (see README)
#
# Outputs go to $HALLUBENCH_OUT (default: ./out). Everything is seeded; on a laptop
# CPU the default run takes about 45 to 60 minutes, mostly bootstrap resampling.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
OUT="${HALLUBENCH_OUT:-$HERE/out}"; mkdir -p "$OUT"
LABELS="$ROOT/results/benchmark_labels.csv.gz"
cd "$HERE/scripts"

if [[ "${1:-}" == "--rebuild" ]]; then
  for s in 00_build_benchmark.py 01_baselines.py 02_logo_grounded.py \
           03_artifact_test.py 04_gt_audit.py 05_judge_confound.py; do
    echo; echo ">>> $s"; python3 "$s"
  done
  LABELS="${HALLUBENCH_OUT:-./out}/benchmark_labels.csv.gz"
fi

echo; echo ">>> 28 integrity checks"
python3 28_sensitivity_checks.py --labels "$LABELS" \
  --judges "$ROOT/data/panel_raw_judge_labels_full.csv" --out "$OUT/acl_checks"

echo; echo ">>> 29 mitigation (prevalence balancing, reference conditioning)"
python3 29_mitigation.py --labels "$LABELS" --out "$OUT/mitigation"

echo; echo ">>> 30 FaithBench (downloads the public data from GitHub if absent)"
FB="$OUT/FaithBench"
[[ -f "$FB/FaithBench.csv" ]] || git clone -q --depth 1 https://github.com/vectara/FaithBench.git "$FB"
python3 30_faithbench.py --faithbench "$FB/FaithBench.csv" --out "$OUT/faithbench"

echo; echo "All done. Outputs in $OUT"
echo "To score your own detector: see 'Evaluate your detector' in pipeline/README.md"
