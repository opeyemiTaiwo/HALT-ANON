# Fixed external judge (Qwen3.8-27B)

## Agreement
| type   |   n_rater_agreed |   kappa_qwen_vs_human |   kappa_panel_vs_human |   kappa_qwen_vs_panel_crossed |
|:-------|-----------------:|----------------------:|-----------------------:|------------------------------:|
| H1     |               62 |                 0.335 |                  0.173 |                         0.344 |
| H2     |               99 |                 0.553 |                  0.631 |                         0.488 |
| H3     |              110 |                 0.584 |                  0.495 |                         0.631 |
| H4     |              103 |                 0.472 |                  0.622 |                         0.487 |
| H5     |               64 |                 0.089 |                  0.564 |                         0.463 |
| H6     |               84 |                 0.388 |                  0.588 |                         0.524 |

## Source rates
| labels   | axis        | quantity      |   point |   ci_low |   ci_high |
|:---------|:------------|:--------------|--------:|---------:|----------:|
| qwen     | fabrication | rate_Claude   |   0.621 |    0.597 |     0.644 |
| qwen     | fabrication | rate_GPT      |   0.239 |    0.22  |     0.26  |
| qwen     | fabrication | rate_Gemini   |   0.599 |    0.575 |     0.623 |
| qwen     | fabrication | Claude-GPT    |   0.382 |    0.357 |     0.406 |
| qwen     | fabrication | Gemini-GPT    |   0.36  |    0.331 |     0.389 |
| qwen     | fabrication | Claude-Gemini |   0.022 |   -0.008 |     0.053 |
| qwen     | omission    | rate_Claude   |   0.435 |    0.399 |     0.47  |
| qwen     | omission    | rate_GPT      |   0.633 |    0.6   |     0.665 |
| qwen     | omission    | rate_Gemini   |   0.471 |    0.435 |     0.506 |
| qwen     | omission    | Claude-GPT    |  -0.198 |   -0.238 |    -0.159 |
| qwen     | omission    | Gemini-GPT    |  -0.162 |   -0.205 |    -0.119 |
| qwen     | omission    | Claude-Gemini |  -0.036 |   -0.081 |     0.003 |
| qwen     | distortion  | rate_Claude   |   0.439 |    0.411 |     0.465 |
| qwen     | distortion  | rate_GPT      |   0.478 |    0.454 |     0.504 |
| qwen     | distortion  | rate_Gemini   |   0.4   |    0.375 |     0.425 |
| qwen     | distortion  | Claude-GPT    |  -0.039 |   -0.071 |    -0.009 |
| qwen     | distortion  | Gemini-GPT    |  -0.078 |   -0.109 |    -0.047 |
| qwen     | distortion  | Claude-Gemini |   0.039 |    0.007 |     0.07  |
| panel    | fabrication | rate_Claude   |   0.722 |    0.702 |     0.741 |
| panel    | fabrication | rate_GPT      |   0.233 |    0.213 |     0.254 |
| panel    | fabrication | rate_Gemini   |   0.617 |    0.594 |     0.642 |
| panel    | fabrication | Claude-GPT    |   0.489 |    0.463 |     0.515 |
| panel    | fabrication | Gemini-GPT    |   0.384 |    0.355 |     0.412 |
| panel    | fabrication | Claude-Gemini |   0.105 |    0.075 |     0.134 |
| panel    | omission    | rate_Claude   |   0.369 |    0.336 |     0.404 |
| panel    | omission    | rate_GPT      |   0.471 |    0.437 |     0.504 |
| panel    | omission    | rate_Gemini   |   0.456 |    0.422 |     0.491 |
| panel    | omission    | Claude-GPT    |  -0.102 |   -0.14  |    -0.061 |
| panel    | omission    | Gemini-GPT    |  -0.015 |   -0.057 |     0.028 |
| panel    | omission    | Claude-Gemini |  -0.087 |   -0.129 |    -0.046 |
| panel    | distortion  | rate_Claude   |   0.233 |    0.211 |     0.255 |
| panel    | distortion  | rate_GPT      |   0.283 |    0.26  |     0.305 |
| panel    | distortion  | rate_Gemini   |   0.304 |    0.283 |     0.325 |
| panel    | distortion  | Claude-GPT    |  -0.05  |   -0.078 |    -0.022 |
| panel    | distortion  | Gemini-GPT    |   0.021 |   -0.007 |     0.049 |
| panel    | distortion  | Claude-Gemini |  -0.071 |   -0.099 |    -0.041 |

## Detection
| labels   | target      | quantity             |   point |   ci_low |   ci_high |
|:---------|:------------|:---------------------|--------:|---------:|----------:|
| qwen     | H1          | standard             |   0.787 |    0.768 |     0.805 |
| qwen     | H1          | heldout              |   0.614 |    0.586 |     0.641 |
| qwen     | H1          | base_rate            |   0.66  |    0.643 |     0.678 |
| qwen     | H1          | base_fraction        |   0.558 |    0.503 |     0.617 |
| qwen     | H2          | standard             |   0.81  |    0.793 |     0.828 |
| qwen     | H2          | heldout              |   0.718 |    0.695 |     0.741 |
| qwen     | H2          | base_rate            |   0.562 |    0.542 |     0.583 |
| qwen     | H2          | base_fraction        |   0.2   |    0.135 |     0.265 |
| qwen     | H3          | standard             |   0.851 |    0.834 |     0.87  |
| qwen     | H3          | heldout              |   0.776 |    0.755 |     0.8   |
| qwen     | H3          | base_rate            |   0.572 |    0.553 |     0.591 |
| qwen     | H3          | base_fraction        |   0.204 |    0.152 |     0.257 |
| qwen     | H4          | standard             |   0.88  |    0.867 |     0.896 |
| qwen     | H4          | heldout              |   0.802 |    0.783 |     0.821 |
| qwen     | H4          | base_rate            |   0.585 |    0.565 |     0.605 |
| qwen     | H4          | base_fraction        |   0.224 |    0.172 |     0.273 |
| qwen     | H5          | standard             |   0.883 |    0.867 |     0.898 |
| qwen     | H5          | heldout              |   0.748 |    0.719 |     0.779 |
| qwen     | H5          | base_rate            |   0.746 |    0.726 |     0.768 |
| qwen     | H5          | base_fraction        |   0.644 |    0.598 |     0.688 |
| qwen     | H6          | standard             |   0.82  |    0.803 |     0.836 |
| qwen     | H6          | heldout              |   0.597 |    0.567 |     0.627 |
| qwen     | H6          | base_rate            |   0.671 |    0.65  |     0.692 |
| qwen     | H6          | base_fraction        |   0.534 |    0.476 |     0.591 |
| qwen     | fabrication | standard             |   0.83  |    0.819 |     0.841 |
| qwen     | fabrication | heldout              |   0.653 |    0.633 |     0.673 |
| qwen     | fabrication | drop                 |  -0.177 |   -0.196 |    -0.159 |
| qwen     | omission    | standard             |   0.851 |    0.834 |     0.87  |
| qwen     | omission    | heldout              |   0.776 |    0.755 |     0.8   |
| qwen     | omission    | drop                 |  -0.075 |   -0.087 |    -0.062 |
| qwen     | distortion  | standard             |   0.845 |    0.833 |     0.858 |
| qwen     | distortion  | heldout              |   0.76  |    0.745 |     0.775 |
| qwen     | distortion  | drop                 |  -0.086 |   -0.097 |    -0.075 |
| qwen     | ratio       | fab_over_worst_other |   2.066 |    1.79  |     2.35  |
| qwen     | gap         | fab_minus_mean_other |  -0.097 |   -0.114 |    -0.078 |
| panel    | H1          | standard             |   0.892 |    0.879 |     0.903 |
| panel    | H1          | heldout              |   0.609 |    0.583 |     0.635 |
| panel    | H1          | base_rate            |   0.782 |    0.763 |     0.799 |
| panel    | H1          | base_fraction        |   0.721 |    0.68  |     0.76  |
| panel    | H2          | standard             |   0.748 |    0.725 |     0.77  |
| panel    | H2          | heldout              |   0.662 |    0.637 |     0.687 |
| panel    | H2          | base_rate            |   0.571 |    0.547 |     0.596 |
| panel    | H2          | base_fraction        |   0.287 |    0.192 |     0.376 |
| panel    | H3          | standard             |   0.846 |    0.829 |     0.862 |
| panel    | H3          | heldout              |   0.753 |    0.733 |     0.777 |
| panel    | H3          | base_rate            |   0.538 |    0.519 |     0.559 |
| panel    | H3          | base_fraction        |   0.109 |    0.055 |     0.168 |
| panel    | H4          | standard             |   0.832 |    0.814 |     0.849 |
| panel    | H4          | heldout              |   0.715 |    0.692 |     0.738 |
| panel    | H4          | base_rate            |   0.605 |    0.584 |     0.627 |
| panel    | H4          | base_fraction        |   0.317 |    0.258 |     0.377 |
| panel    | H5          | standard             |   0.881 |    0.868 |     0.894 |
| panel    | H5          | heldout              |   0.598 |    0.569 |     0.625 |
| panel    | H5          | base_rate            |   0.767 |    0.746 |     0.786 |
| panel    | H5          | base_fraction        |   0.699 |    0.652 |     0.741 |
| panel    | H6          | standard             |   0.86  |    0.843 |     0.876 |
| panel    | H6          | heldout              |   0.679 |    0.648 |     0.709 |
| panel    | H6          | base_rate            |   0.677 |    0.657 |     0.696 |
| panel    | H6          | base_fraction        |   0.492 |    0.44  |     0.541 |
| panel    | fabrication | standard             |   0.878 |    0.867 |     0.887 |
| panel    | fabrication | heldout              |   0.629 |    0.609 |     0.648 |
| panel    | fabrication | drop                 |  -0.249 |   -0.267 |    -0.23  |
| panel    | omission    | standard             |   0.846 |    0.829 |     0.862 |
| panel    | omission    | heldout              |   0.753 |    0.733 |     0.777 |
| panel    | omission    | drop                 |  -0.093 |   -0.107 |    -0.078 |
| panel    | distortion  | standard             |   0.79  |    0.775 |     0.804 |
| panel    | distortion  | heldout              |   0.688 |    0.671 |     0.706 |
| panel    | distortion  | drop                 |  -0.101 |   -0.116 |    -0.087 |
| panel    | ratio       | fab_over_worst_other |   2.451 |    2.103 |     2.834 |
| panel    | gap         | fab_minus_mean_other |  -0.152 |   -0.173 |    -0.13  |
