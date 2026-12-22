# HALT: Hallucination Across LLMs and Techniques

Anonymous artifact for a double-blind submission.

**Paper:** *Recognizing the Generator, Not the Hallucination: Evaluating Detectors on Forensic Video Reports from Multiple LLMs*

## What this is

Hallucination detectors are usually scored on text mixed from several LLMs
that hallucinate at different rates, so a detector can score well by
recognizing which LLM wrote the text (its generator) instead of assessing
factuality. This artifact makes that testable on a corpus of 19,361 long-form
forensic reports written by three multimodal LLMs (Claude, GPT and Gemini)
under eight prompting strategies, each describing all 807 UCF-Crime
surveillance videos. Each report is labelled for six hallucination types by a
panel of two LLM judges that never includes the report's writer. Because the
corpus is fully crossed, a generator can be withheld while the videos and
prompts stay fixed.

The evaluation has two controls. A generator-only baseline knows only which
LLM wrote a report and never reads it. Fixed-test scoring evaluates a detector
that saw a generator during training and a detector that did not on the same
reports, within each generator, so that the difference is not affected by
mixing generators in the test set.

The corpus, per-judge verdicts and rubrics were released by Adeniran et al.
(2026). This artifact adds the unseen-generator splits, per-type reliability
tiers, the detectors (a generator-only baseline, logistic regression,
fine-tuned DeBERTa-v3 and ModernBERT encoders, and zero-shot Qwen3.8-27B), and
the analyses in Section 4.

## Layout

```
paper/             LaTeX source and ACL style files
pipeline/          the analysis, runnable locally or in Colab
data/              per-judge verdicts and the two human raters' labels (inputs)
results/           every output the paper's numbers come from
results/rebuttal/  outputs of the additional analyses (Sections 4.2 to 4.5, Appendices A to O)
figures/           figures as vector PDF, with the scripts that generate them
figures/png/       the same figures as 300 dpi PNG, for viewing here
```

## Reproducing the paper

`pipeline/HALT_complete_pipeline.ipynb` runs everything in Colab and is the
easiest entry point. It rebuilds the labels from the raw per-judge verdicts,
creates the splits, and reproduces every table. Parts 1 to 5 need only CPU;
the encoder, zero-shot and entailment detectors need a GPU.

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
The raw file is distributed with the corpus of Adeniran et al. (2026).

**One trap worth knowing.** `full_labeled_dataset_full.csv` aggregates the two
judges disjunctively and reports 98.5% any-hallucination. The released label is
the two-judge conjunction and gives 91.1%. `00_build_benchmark.py` derives
labels from `panel_raw_judge_labels_full.csv` only, and uses the other file for
report text alone.

## Where the paper's numbers come from

Every loss in the paper uses fixed-test scoring. The four scripts below produce
them; each runs on CPU except step 35, and each states its usage in its header.

| Result (paper location) | Script | Output in `results/rebuttal/` |
|---|---|---|
| Generator-only baseline (4.2, Table 2, Figure 1) | `28_sensitivity_checks.py` | `acl_checks/` |
| Strategy-only baseline and strategy identification (4.2, Table 2) | `33_strategy_only.py` | `strategy_only/` |
| Fixed-test losses for the linear detectors, mixing inflation, size-matched check, mitigation (4.2, 4.4, Tables 3 and 5, Figure 1, App. A) | `34_fixed_test.py` | `fixed_test/` |
| Fixed-test losses for the encoders (4.2, Table 3, App. A) | `18_encoder_preds.py` (GPU), then `36_fixed_test_more.py --pred-dir` | `runs/encoder_preds/`, `fixed_test_more/encoders_fixed.csv` |
| One external judge reading full reports: verdicts, agreement with the human raters, rates per generator (4.3, App. E) | `35_qwen_untruncated.py` (GPU), then `23_rebuttal_qwen.py` | `qwen_untruncated/` |
| One external judge, fixed-test losses for full and capped reports (4.3, Table 4, App. E) | `36_fixed_test_more.py --qwen` | `fixed_test_more/judge_untruncated_fixed.csv`, `judge_capped_fixed.csv` |
| RAGTruth under fixed-test scoring (4.5, App. I) | `36_fixed_test_more.py --ragtruth` | `fixed_test_more/ragtruth_fixed.csv` |
| FaithBench under fixed-test scoring (4.5, App. M) | `36_fixed_test_more.py --faithbench` | `fixed_test_more/faithbench_fixed.csv` |
| Mitigation against the human raters' labels, generator and videos unseen (4.5, Table 6, App. N) | `32_human_label_check.py --strict` | `human_check_strict/` |
| Video-based labels for the 130 human-validated reports: rater agreement, agreement with the panel and with the earlier human labels, panel rate minus video rate by generator (4.5, App. O) | `27_video_labels.py` | `video_labels/` |
| Labels, splits, reliability tiers (Table 1) | `00_build_benchmark.py` | `results/benchmark_labels.csv.gz`, `results/label_reliability_tiers.csv` |
| Held-out-strategy and identity-ablation baselines (App. B, C) | `01_baselines.py` | `results/baseline_results.csv` |
| Judge-pair confound and within-judge transfer (4.3, App. D, E) | `05_judge_confound.py`, `16_rebuttal_judges.py` | `results/judge_confound.csv`, `core/` |
| Length against panel and human labels (4.3, App. F, H) | `17_rebuttal_length.py`, `25_rebuttal_gaps.py` | `length_released/`, `gaps/` |
| Generator-only share across partitions, agreement on all 130 reports (App. H) | `25_rebuttal_gaps.py` | `gaps/` |

Intervals are 95% percentile intervals from 1,000 bootstrap resamples of
videos (prompts for RAGTruth, documents for FaithBench), seed 42.

**Label reliability.** `label_reliability_tiers.csv` and Table 1 score the
released labels (the two-judge conjunction every detector is trained on)
against the human raters' labels.

## Earlier analyses kept for reference

The following outputs compare a standard-split AUC, mixed over the three
generators, with a within-generator AUC on a held-out generator. That
comparison includes test composition, so the paper reports it only in
Table 10 (Appendix A), beside the fixed-test losses. The files remain here for
transparency.

| Analysis | Script | Output |
|---|---|---|
| Held-out generator with intervals, per fold | `02_logo_grounded.py`, `14_rebuttal_core.py` | `results/logo_results.csv`, `logo_auc_ci.csv`, `rebuttal/core/` |
| Strict split, all detectors | `26_strict_linear.py`, `22_rebuttal_encoders.py` | `results/logo_strict_results.csv`, `rebuttal/strict_linear/`, `rebuttal/encoders/` |
| One external judge with capped reports | `19_qwen_crossed.py`, `23_rebuttal_qwen.py` | `rebuttal/runs/qwen_crossed_raw.csv`, `rebuttal/qwen/` |
| RAGTruth and FaithBench with one score over all generators | `20_ragtruth.py`, `30_faithbench.py` | `rebuttal/ragtruth/`, `rebuttal/faithbench/` |
| Mitigation with a mixed standard score | `29_mitigation.py` | `rebuttal/mitigation/`, `rebuttal/mitigation_strict/` |
| Training-only vocabulary and other sensitivity checks | `24_trainvocab.py`, `15_rebuttal_subsets.py` | `rebuttal/core2/`, `rebuttal/core/` |

## Evaluate your detector

`results/leaderboard.csv` ranks detectors by held-out-generator binary AUC,
with the fabrication ratio and its interval, under the earlier mixed
comparison. To add yours, train it four times
(standard split, and once without each generator), score the test reports, and
run:

```
cd pipeline/scripts
python3 31_evaluate_detector.py --labels ../../results/benchmark_labels.csv.gz \
    --pred my_predictions.csv --name "my detector" --leaderboard ../../results/leaderboard.csv
```

The prediction file has one row per scored report: `model, technique, video,
condition` (`standard`, `loso_Claude`, `loso_GPT`, `loso_Gemini`) and a score
column for each target you predict (`H1` to `H6`, `any_hallucination`).
`pipeline/examples/make_baserate_predictions.py` writes such a file for the
generator-only baseline, which never reads the report text; use it as a
template, and as the floor a detector should clear.
