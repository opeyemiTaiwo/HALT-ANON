# HALT — Hallucination Across LLMs and Techniques

Anonymous artifact for a double-blind submission.

**Paper:** *HALT: Held-Out-Source Evaluation for Hallucination Detection in Forensic Video Reporting*

## What this is

Hallucination detectors are almost always evaluated on text from the same LLMs
that produced their training data. HALT makes the alternative testable, on a
corpus of 19,361 long-form forensic reports written by three frontier
multimodal LLMs under eight prompting strategies over 807 surveillance videos,
labelled for six hallucination types by a cross-judging panel in which no model
scores its own output. Because the corpus is fully crossed, the writing model
can be withheld while the inputs stay fixed.

The corpus, per-judge verdicts and rubrics were released with the prior study
that produced them. New here are the held-out-source split and three other
video-disjoint partitions, per-type reliability tiers, detectors spanning
linear, reference-conditioned, fine-tuned encoder and entailment features, and
the analyses in Section 4.

## Layout

```
paper/             LaTeX source and ACL style files
pipeline/          the analysis, runnable locally or in Colab
data/              per-judge verdicts and the two human raters' labels (inputs)
results/           every output the paper's numbers come from
results/rebuttal/  outputs of the analyses added in the revision
figures/           figures as vector PDF, with the scripts that generate them
figures/png/       the same figures as 300 dpi PNG, for viewing here
APPENDIX.md        a convenience copy of the paper's appendix tables
```

## Reproducing the paper

`pipeline/HALT_complete_pipeline.ipynb` runs everything in Colab and is the
easiest entry point. It rebuilds the labels from the raw per-judge verdicts,
creates the splits, and reproduces every table. Parts 1 to 5 need only CPU;
the encoder, prompted-LLM and entailment detectors need a GPU.

**One command, no extra inputs.** From the released benchmark in `results/`
and the files in `data/`, this reproduces the integrity checks, the mitigation
result and the FaithBench check on CPU (about 45 to 60 minutes, mostly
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

## Where the paper's numbers come from

| Result | File |
|---|---|
| Labels, splits, reliability tiers | `results/benchmark_labels.csv.gz`, `label_reliability_tiers.csv` |
| Same-source and held-out-strategy baselines | `results/baseline_results.csv` |
| Leave-one-source-out, with intervals | `results/logo_results.csv`, `logo_auc_ci.csv` |
| Video-disjoint robustness check | `results/logo_strict_results.csv` |
| Source classification and base-rate predictor | `results/shortcut_test.csv` |
| Report-level bootstrap from the submission (superseded by the video-clustered one below) | `results/bootstrap_diff.csv`, `bootstrap_diff_noH1.csv` |
| Encoder detectors | `results/encoder_results_*.csv` |
| Entailment grounding | produced by `pipeline/scripts/11_nli_grounding.py` (GPU) |
| Length against human labels (submission version) | `results/artifact_test.csv` |
| Judge-pair confound | `results/judge_confound.csv` |

Retired runs are under `results/retired/` and feed nothing.

## Analyses added in the revision

`pipeline/HALT_rebuttal_analyses.ipynb` reproduces all of them in Colab; each
script also runs locally (usage in its header). Inputs are in `data/` and
`results/benchmark_labels.csv.gz`; nothing else is needed.

| Result (paper location) | Script | Output in `results/rebuttal/` |
|---|---|---|
| Video-clustered paired bootstrap, per-fold ratios, strict split, untruncated subset, base-rate fractions (4.3, 4.4, App. D, I) | `14_rebuttal_core.py`, `15_rebuttal_subsets.py` | `core/` |
| Within-judge transfer, AND/OR rule, rates in matched cells (4.6, App. F) | `16_rebuttal_judges.py` | `core/A1_A3_judge_transfer.csv`, `core/A3_rates_matched_cells.csv` |
| Length against panel and human labels, released labels (Table 4) | `17_rebuttal_length.py` | `length_released/` |
| Encoders with saved predictions and intervals (Table 2, App. D) | `18_encoder_preds.py`, then `22_rebuttal_encoders.py` | `runs/encoder_preds/`, `encoders/` |
| One fixed external judge, Qwen3.8-27B (4.6, App. F) | `19_qwen_crossed.py`, then `23_rebuttal_qwen.py` | `runs/qwen_crossed_raw.csv`, `qwen/` |
| RAGTruth replication (4.4, App. J) | `20_ragtruth.py` | `ragtruth/` |
| Training-only TF-IDF vocabulary (App. I) | `24_trainvocab.py` | `core2/` |
| Base-rate fraction across partitions, length within video, agreement on all 130 reports (App. I) | `25_rebuttal_gaps.py` | `gaps/` |
| Strict split for the surface, surface-noid and grounded detectors (App. D) | `26_strict_linear.py` | `strict_linear/` |
| Training-only vocabulary, single-judge and longest-report checks (4.2, App. I) | `28_sensitivity_checks.py` | `acl_checks/` |
| Mitigation: prevalence balancing and reference conditioning (4.4, Table 5, Figure 1) | `29_mitigation.py` | `mitigation/` |
| FaithBench replication (4.4, App. N) | `30_faithbench.py` | `faithbench/` |
| Mitigation against the human raters' labels, writer and videos unseen (4.4, App. O) | `32_human_label_check.py --strict` | `human_check_strict/` |
| Mitigation against the human raters' labels with shared videos (App. O) | `32_human_label_check.py` | `human_check/` |
| Mitigation with unseen videos as well as an unseen writer (4.4, App. P) | `29_mitigation.py --strict` | `mitigation_strict/` |

**Label reliability.** `label_reliability_tiers.csv` and Table 1 score the
released labels (the two-judge conjunction every detector is trained on)
against the human raters. An earlier version scored `Panel-A-scores-807.xlsx`,
a different aggregation of the same verdicts distributed with the prior study's
validation subset; `00_build_benchmark.py` no longer reads it.

## Evaluate your detector

`results/leaderboard.csv` ranks detectors by held-out-source binary AUC, with
the fabrication asymmetry ratio and its interval. To add yours, train it four
times (standard split, and once without each source LLM), score the test
reports, and run:

```
cd pipeline/scripts
python3 31_evaluate_detector.py --labels ../../results/benchmark_labels.csv.gz \
    --pred my_predictions.csv --name "my detector" --leaderboard ../../results/leaderboard.csv
```

The prediction file has one row per scored report: `model, technique, video,
condition` (`standard`, `loso_Claude`, `loso_GPT`, `loso_Gemini`) and a score
column for each target you predict (`H1` to `H6`, `any_hallucination`).
`pipeline/examples/make_baserate_predictions.py` writes such a file for the
text-blind base-rate predictor; use it as a template, and as the floor a
detector should clear.

## Appendix

`APPENDIX.md` mirrors Appendices A to H of the paper. The paper's own appendix
is in the PDF after the references; this copy is for reading in the browser.
