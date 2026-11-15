# Fixed external judge (Qwen3.8-27B)

## Agreement
| type   |   n_rater_agreed |   kappa_qwen_vs_human |   kappa_panel_vs_human |   kappa_qwen_vs_panel_crossed |
|:-------|-----------------:|----------------------:|-----------------------:|------------------------------:|
| H1     |               62 |                 0.313 |                  0.173 |                         0.33  |
| H2     |               99 |                 0.474 |                  0.631 |                         0.538 |
| H3     |              110 |                 0.451 |                  0.495 |                         0.686 |
| H4     |              103 |                 0.369 |                  0.622 |                         0.548 |
| H5     |               64 |                 0.032 |                  0.564 |                         0.483 |
| H6     |               84 |                 0.272 |                  0.588 |                         0.533 |

## Source rates
| labels   | axis        | quantity      |   point |   ci_low |   ci_high |
|:---------|:------------|:--------------|--------:|---------:|----------:|
| qwen     | fabrication | rate_Claude   |   0.594 |    0.569 |     0.618 |
| qwen     | fabrication | rate_GPT      |   0.236 |    0.217 |     0.256 |
| qwen     | fabrication | rate_Gemini   |   0.593 |    0.569 |     0.617 |
| qwen     | fabrication | Claude-GPT    |   0.358 |    0.331 |     0.383 |
| qwen     | fabrication | Gemini-GPT    |   0.357 |    0.328 |     0.385 |
| qwen     | fabrication | Claude-Gemini |   0.001 |   -0.028 |     0.032 |
| qwen     | omission    | rate_Claude   |   0.445 |    0.41  |     0.478 |
| qwen     | omission    | rate_GPT      |   0.631 |    0.599 |     0.663 |
| qwen     | omission    | rate_Gemini   |   0.527 |    0.494 |     0.56  |
| qwen     | omission    | Claude-GPT    |  -0.186 |   -0.226 |    -0.149 |
| qwen     | omission    | Gemini-GPT    |  -0.104 |   -0.147 |    -0.062 |
| qwen     | omission    | Claude-Gemini |  -0.082 |   -0.126 |    -0.043 |
| qwen     | distortion  | rate_Claude   |   0.448 |    0.421 |     0.473 |
| qwen     | distortion  | rate_GPT      |   0.463 |    0.44  |     0.488 |
| qwen     | distortion  | rate_Gemini   |   0.379 |    0.354 |     0.403 |
| qwen     | distortion  | Claude-GPT    |  -0.015 |   -0.047 |     0.014 |
| qwen     | distortion  | Gemini-GPT    |  -0.085 |   -0.116 |    -0.053 |
| qwen     | distortion  | Claude-Gemini |   0.069 |    0.038 |     0.099 |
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
| qwen     | H1          | standard             |   0.775 |    0.754 |     0.793 |
| qwen     | H1          | heldout              |   0.594 |    0.566 |     0.624 |
| qwen     | H1          | base_rate            |   0.643 |    0.625 |     0.66  |
| qwen     | H1          | base_fraction        |   0.522 |    0.465 |     0.583 |
| qwen     | H2          | standard             |   0.795 |    0.778 |     0.813 |
| qwen     | H2          | heldout              |   0.698 |    0.675 |     0.72  |
| qwen     | H2          | base_rate            |   0.566 |    0.546 |     0.588 |
| qwen     | H2          | base_fraction        |   0.225 |    0.16  |     0.298 |
| qwen     | H3          | standard             |   0.847 |    0.83  |     0.864 |
| qwen     | H3          | heldout              |   0.743 |    0.723 |     0.765 |
| qwen     | H3          | base_rate            |   0.573 |    0.555 |     0.592 |
| qwen     | H3          | base_fraction        |   0.211 |    0.159 |     0.265 |
| qwen     | H4          | standard             |   0.861 |    0.846 |     0.877 |
| qwen     | H4          | heldout              |   0.754 |    0.734 |     0.775 |
| qwen     | H4          | base_rate            |   0.59  |    0.57  |     0.611 |
| qwen     | H4          | base_fraction        |   0.249 |    0.197 |     0.306 |
| qwen     | H5          | standard             |   0.878 |    0.864 |     0.894 |
| qwen     | H5          | heldout              |   0.75  |    0.724 |     0.776 |
| qwen     | H5          | base_rate            |   0.746 |    0.725 |     0.769 |
| qwen     | H5          | base_fraction        |   0.651 |    0.606 |     0.694 |
| qwen     | H6          | standard             |   0.799 |    0.779 |     0.816 |
| qwen     | H6          | heldout              |   0.595 |    0.561 |     0.626 |
| qwen     | H6          | base_rate            |   0.653 |    0.633 |     0.673 |
| qwen     | H6          | base_fraction        |   0.513 |    0.454 |     0.574 |
| qwen     | fabrication | standard             |   0.817 |    0.805 |     0.829 |
| qwen     | fabrication | heldout              |   0.646 |    0.628 |     0.666 |
| qwen     | fabrication | drop                 |  -0.171 |   -0.189 |    -0.153 |
| qwen     | omission    | standard             |   0.847 |    0.83  |     0.864 |
| qwen     | omission    | heldout              |   0.743 |    0.723 |     0.765 |
| qwen     | omission    | drop                 |  -0.105 |   -0.119 |    -0.09  |
| qwen     | distortion  | standard             |   0.828 |    0.816 |     0.841 |
| qwen     | distortion  | heldout              |   0.726 |    0.711 |     0.742 |
| qwen     | distortion  | drop                 |  -0.102 |   -0.115 |    -0.09  |
| qwen     | ratio       | fab_over_worst_other |   1.634 |    1.381 |     1.824 |
| qwen     | gap         | fab_minus_mean_other |  -0.068 |   -0.087 |    -0.049 |
| panel    | H1          | standard             |   0.892 |    0.88  |     0.904 |
| panel    | H1          | heldout              |   0.612 |    0.587 |     0.639 |
| panel    | H1          | base_rate            |   0.782 |    0.761 |     0.8   |
| panel    | H1          | base_fraction        |   0.718 |    0.671 |     0.755 |
| panel    | H2          | standard             |   0.742 |    0.718 |     0.765 |
| panel    | H2          | heldout              |   0.658 |    0.633 |     0.685 |
| panel    | H2          | base_rate            |   0.568 |    0.543 |     0.592 |
| panel    | H2          | base_fraction        |   0.28  |    0.18  |     0.376 |
| panel    | H3          | standard             |   0.844 |    0.828 |     0.862 |
| panel    | H3          | heldout              |   0.751 |    0.732 |     0.774 |
| panel    | H3          | base_rate            |   0.534 |    0.515 |     0.555 |
| panel    | H3          | base_fraction        |   0.1   |    0.043 |     0.157 |
| panel    | H4          | standard             |   0.83  |    0.812 |     0.848 |
| panel    | H4          | heldout              |   0.711 |    0.688 |     0.734 |
| panel    | H4          | base_rate            |   0.607 |    0.587 |     0.628 |
| panel    | H4          | base_fraction        |   0.324 |    0.267 |     0.383 |
| panel    | H5          | standard             |   0.882 |    0.868 |     0.894 |
| panel    | H5          | heldout              |   0.592 |    0.564 |     0.62  |
| panel    | H5          | base_rate            |   0.761 |    0.741 |     0.781 |
| panel    | H5          | base_fraction        |   0.685 |    0.64  |     0.726 |
| panel    | H6          | standard             |   0.855 |    0.838 |     0.871 |
| panel    | H6          | heldout              |   0.671 |    0.64  |     0.702 |
| panel    | H6          | base_rate            |   0.677 |    0.657 |     0.695 |
| panel    | H6          | base_fraction        |   0.499 |    0.448 |     0.547 |
| panel    | fabrication | standard             |   0.876 |    0.866 |     0.886 |
| panel    | fabrication | heldout              |   0.625 |    0.607 |     0.646 |
| panel    | fabrication | drop                 |  -0.251 |   -0.27  |    -0.231 |
| panel    | omission    | standard             |   0.844 |    0.828 |     0.862 |
| panel    | omission    | heldout              |   0.751 |    0.732 |     0.774 |
| panel    | omission    | drop                 |  -0.093 |   -0.107 |    -0.079 |
| panel    | distortion  | standard             |   0.786 |    0.77  |     0.802 |
| panel    | distortion  | heldout              |   0.684 |    0.666 |     0.703 |
| panel    | distortion  | drop                 |  -0.102 |   -0.116 |    -0.087 |
| panel    | ratio       | fab_over_worst_other |   2.473 |    2.128 |     2.871 |
| panel    | gap         | fab_minus_mean_other |  -0.154 |   -0.176 |    -0.132 |
