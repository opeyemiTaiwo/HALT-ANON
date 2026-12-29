# HALT: Hallucination Across LLMs and Techniques

Anonymous artifact for a double-blind submission.

**Paper:** *How Much of a Hallucination Detector's Score Is the Generator? Evaluating Detectors on Forensic Video Reports from Multiple LLMs*

## What this is

Hallucination detectors are usually trained and scored on text from several
LLMs at once. When those LLMs hallucinate at different rates, one score over
all of them rewards a detector for recognizing which LLM wrote a text. HALT
measures how much of a detector's score comes from that, on a corpus of 19,361
forensic reports written by three multimodal LLMs under eight prompting
strategies over 807 surveillance videos, labelled for six error types by a
panel in which no LLM judges its own report. Because every LLM and every
strategy describes the same videos, the generator or the strategy can be
withheld from training while the inputs stay fixed.

The corpus, per-judge verdicts and rubrics were released with the prior study
that produced them. New here are the video-disjoint splits, per-type
reliability tiers, the detectors (text-blind baselines, logistic regression,
fine-tuned encoders, a prompted LLM), fixed-test scoring with its exact split
of the mixed AUC, and the analyses in Section 4 and the appendices.

## Layout

```
paper/             LaTeX source and ACL style files
pipeline/          the analysis scripts, runnable locally or in Colab
data/              per-judge verdicts and the two human raters' labels (inputs)
results/           benchmark labels, splits and the first set of outputs
results/rebuttal/  outputs of every later analysis, one folder per script
figures/           figures as vector PDF, with the scripts that generate them
figures/png/       the same figures as 300 dpi PNG, for viewing here
```

## Reproducing the paper

`pipeline/HALT_complete_pipeline.ipynb` rebuilds the labels from the raw
per-judge verdicts and creates the splits in Colab. Every later analysis is
one script in `pipeline/scripts/`, with its usage and runtime in its header;
the tables below say which script produces which result.

**One command, no extra inputs.** From the released benchmark in `results/`
and the files in `data/`, this reproduces the generator-only baseline checks (step 28), the
mitigation under the mixed comparison (step 29) and the FaithBench check
(step 30) on CPU (about 45 to 60 minutes, mostly
bootstrap resampling):

```
pip install -r pipeline/requirements.txt
cd pipeline && ./run_all.sh
```

To also rebuild the benchmark and baselines from the raw per-judge files
(steps 00 to 05), put the input files listed in `pipeline/README.md` in a
folder, then:

```
export HALLUBENCH_RAW=/path/to/raw
export HALLUBENCH_OUT=/path/to/output
cd pipeline && ./run_all.sh --rebuild
```

`full_labeled_dataset_full.csv`, which step 00 reads for report text, is not in
this artifact because the same text is already in
`results/benchmark_labels.csv.gz`; every analysis after step 00 reads that file.
The raw file is distributed with the prior study's corpus.

**One trap worth knowing.** `full_labeled_dataset_full.csv` aggregates the two
judges disjunctively and reports 98.5% any-hallucination. The released label is
the two-judge conjunction and gives 91.1%. `00_build_benchmark.py` derives
labels from `panel_raw_judge_labels_full.csv` only, and uses the other file for
report text alone.

## Fixed-test scoring

The paper's main quantities come from scoring two models on the same test
reports: one trained on all generators (seen) and one trained without the
report's generator (unseen).

```
mixed      one AUC over the test reports of all generators, seen model
seen       AUC within each generator's test reports, mean over generators
unseen     the same, for the model that did not see the generator
inflation  mixed minus seen    (what scoring the generators together adds)
loss       seen minus unseen   (what the detector loses on an unseen generator)
```

The inflation splits exactly into a between term and a weighting term
(Appendix C). The same scoring applies to prompting strategies, with the
strategy in place of the generator.

The fixed-test runs, all on CPU:

```
cd pipeline/scripts
L=../../results/benchmark_labels.csv.gz
R=../../results/rebuttal

python3 34_fixed_test.py          --labels $L --out $R/fixed_test
python3 37_fixed_test_strategy.py --labels $L --out $R/fixed_test_strategy
python3 38_decomposition_and_tasks.py --labels $L \
    --pred-dir $R/fixed_test_strategy/predictions \
    --ragtruth /path/to/RAGTruth --out $R/decomposition
```

Step 37 saves its predictions after each training set and resumes from them,
so an interrupted run continues where it stopped. Step 38 reads those
predictions and retrains nothing for the HALT part. RAGTruth is not
redistributed here; clone it from its authors' repository and pass the path.

## Score your own detector

`pipeline/scripts/fixed_test_scoring.py` is a self-contained tool (NumPy and
SciPy only) for any detector and any grouping of the test texts:

```python
from fixed_test_scoring import fixed_test, mixing_decomposition, bootstrap

r = fixed_test(y, score_seen, score_unseen, group)   # mixed, seen, unseen, inflation, loss
d = mixing_decomposition(y, score_seen, group)       # between term and weighting term
```

`y` is the binary label, `score_seen` and `score_unseen` are the two models'
scores on the same test texts, and `group` is the generator (or the prompting
strategy) of each text. `bootstrap` gives 95% intervals from resampling a
cluster variable such as the video. Running the file directly performs a
self-check of the identities.

## Where the paper's numbers come from

Outputs are in `results/rebuttal/` unless a path is given.

| Result (paper location) | Script | Output |
|---|---|---|
| Label reliability by type (4.1, Table 1) | `00_build_benchmark.py` | `results/label_reliability_tiers.csv` |
| Generator-only baseline, training-only vocabulary (4.2, Table 2) | `28_sensitivity_checks.py` | `acl_checks/` |
| Strategy-only baseline (4.2, Table 2) | `33_strategy_only.py` | `strategy_only/` |
| Fixed-test scoring for the logistic-regression detectors, with and without mitigation (4.2, 4.4, Figure 1, Tables 3 and 6, App. D) | `34_fixed_test.py` | `fixed_test/` |
| Encoder predictions (Table 3, App. D) | `18_encoder_preds.py` | `runs/encoder_preds/` |
| Fixed-test scoring for the encoders, RAGTruth and FaithBench, and for the labels of one external judge (Table 3, 4.3, Table 5, App. A, D, F, G) | `36_fixed_test_more.py` | `fixed_test_more/` |
| Prompting strategies under fixed-test scoring (4.2, Table 4, App. B) | `37_fixed_test_strategy.py` | `fixed_test_strategy/` |
| Exact split of the mixed AUC; RAGTruth inside each task (4.2, 4.5, App. C, F) | `38_decomposition_and_tasks.py`, `fixed_test_scoring.py` | `decomposition/` |
| One external judge, Qwen3.8-27B, with the panel's character caps (4.3, App. A) | `19_qwen_crossed.py`, then `23_rebuttal_qwen.py` | `runs/qwen_crossed_raw.csv`, `qwen/` |
| The same judge reading full reports (4.3, App. A) | `35_qwen_untruncated.py`, then `23_rebuttal_qwen.py` | `qwen_untruncated/` |
| RAGTruth, generator-only share and mixed comparison (4.5, App. F) | `20_ragtruth.py` | `ragtruth/` |
| FaithBench (4.5, App. G) | `30_faithbench.py` | `faithbench/` |
| Robustness checks: video partitions, base-rate fraction, panel against each rater, length within video (App. H) | `14_rebuttal_core.py`, `15_rebuttal_subsets.py`, `25_rebuttal_gaps.py` | `core/`, `gaps/` |
| Judge-pair agreement and within-judge rates (App. I) | `05_judge_confound.py`, `16_rebuttal_judges.py` | `results/judge_confound.csv`, `core/A1_A3_judge_transfer.csv`, `core/A3_rates_matched_cells.csv` |
| Single features against panel and human labels (App. J) | `17_rebuttal_length.py`, `03_artifact_test.py` | `length_released/`, `results/artifact_test.csv` |
| Mitigated detectors against the human raters' labels (4.5, App. K) | `32_human_label_check.py --strict` | `human_check_strict/` |
| Video-based labels for the 130 human-validated reports (4.5, App. L) | `27_video_labels.py` | `video_labels_results/` |
| Older versions of the three generators (App. N) | `13_cross_generation.py` | `results/cross_generation_results.csv` |

Three notes on inputs.

1. `27_video_labels.py` reads the two video raters' workbooks and the table
   that maps the blinded report numbers back to the reports. These files are
   not in the artifact; the script's outputs are.
2. `36_fixed_test_more.py` reads RAGTruth and FaithBench from their authors'
   releases, which are not redistributed here.
3. The scripts' headers and column names keep some earlier wording: `loso` or
   `strict` for training without a generator, `pooled` for the mixed AUC, and
   `composition` for the mixing inflation.

## Earlier analyses kept in the artifact

These outputs come from earlier versions of the analysis. The paper's tables
no longer draw on them, and they are kept so that every script has its output.

| Analysis | Script | Output |
|---|---|---|
| First baselines and leave-one-generator-out runs | `01_baselines.py`, `02_logo_grounded.py` | `results/baseline_results.csv`, `logo_results.csv`, `logo_auc_ci.csv`, `logo_strict_results.csv` |
| Generator classification and base-rate predictor | `08_shortcut_test.py` | `results/shortcut_test.csv` |
| Report-level bootstrap | `09_bootstrap_diff.py` | `results/bootstrap_diff.csv`, `bootstrap_diff_noH1.csv` |
| First encoder runs | `06_encoder_detector.py`, `22_rebuttal_encoders.py` | `results/encoder_results_*.csv`, `results/rebuttal/encoders/` |
| Training-only vocabulary on all splits | `24_trainvocab.py` | `results/rebuttal/core2/` |
| Video-disjoint split for the linear detectors | `26_strict_linear.py` | `results/rebuttal/strict_linear/` |
| Mitigation under the mixed comparison | `29_mitigation.py`, `29_mitigation.py --strict` | `results/rebuttal/mitigation/`, `mitigation_strict/` |
| Mitigation against human labels with shared videos | `32_human_label_check.py` | `results/rebuttal/human_check/` |
| Detector ranking under the mixed comparison | `31_evaluate_detector.py` | `results/leaderboard.csv` |

**Label reliability.** `label_reliability_tiers.csv` and Table 1 score the
released labels (the two-judge conjunction every detector is trained on)
against the human raters. An earlier version scored `Panel-A-scores-807.xlsx`,
a different aggregation of the same verdicts distributed with the prior study's
validation subset; `00_build_benchmark.py` no longer reads it.
