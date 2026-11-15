# RAGTruth, HALT protocol

| model               |   baseless |   conflict |   any |
|:--------------------|-----------:|-----------:|------:|
| gpt-3.5-turbo-0613  |      0.072 |      0.077 | 0.135 |
| gpt-4-0613          |      0.093 |      0.051 | 0.137 |
| llama-2-13b-chat    |      0.441 |      0.316 | 0.566 |
| llama-2-70b-chat    |      0.377 |      0.192 | 0.47  |
| llama-2-7b-chat     |      0.436 |      0.305 | 0.618 |
| mistral-7B-instruct |      0.464 |      0.361 | 0.659 |

| task     | target   | quantity                     |   point |   ci_low |   ci_high |
|:---------|:---------|:-----------------------------|--------:|---------:|----------:|
| ALL      | baseless | standard                     |   0.777 |    0.751 |     0.801 |
| ALL      | baseless | logo                         |   0.716 |    0.677 |     0.752 |
| ALL      | baseless | within                       |   0.756 |    0.72  |     0.789 |
| ALL      | baseless | base_rate                    |   0.691 |    0.674 |     0.71  |
| ALL      | baseless | logo_drop                    |  -0.061 |   -0.091 |    -0.036 |
| ALL      | baseless | within_drop                  |  -0.021 |   -0.05  |     0.006 |
| ALL      | baseless | base_fraction                |   0.69  |    0.617 |     0.781 |
| ALL      | conflict | standard                     |   0.836 |    0.81  |     0.858 |
| ALL      | conflict | logo                         |   0.807 |    0.777 |     0.836 |
| ALL      | conflict | within                       |   0.818 |    0.786 |     0.848 |
| ALL      | conflict | base_rate                    |   0.692 |    0.671 |     0.711 |
| ALL      | conflict | logo_drop                    |  -0.029 |   -0.05  |    -0.009 |
| ALL      | conflict | within_drop                  |  -0.018 |   -0.04  |     0.007 |
| ALL      | conflict | base_fraction                |   0.57  |    0.503 |     0.645 |
| ALL      | any      | standard                     |   0.815 |    0.796 |     0.835 |
| ALL      | any      | logo                         |   0.785 |    0.76  |     0.807 |
| ALL      | any      | within                       |   0.816 |    0.794 |     0.838 |
| ALL      | any      | base_rate                    |   0.719 |    0.704 |     0.736 |
| ALL      | any      | logo_drop                    |  -0.03  |   -0.047 |    -0.015 |
| ALL      | any      | within_drop                  |   0.001 |   -0.017 |     0.02  |
| ALL      | any      | base_fraction                |   0.695 |    0.638 |     0.757 |
| ALL      | ratio    | logo_baseless_over_conflict  |   2.1   |    0.939 |     7.11  |
| ALL      | gap      | logo_baseless_minus_conflict |  -0.032 |   -0.067 |     0.003 |
| Data2txt | baseless | standard                     |   0.762 |    0.728 |     0.792 |
| Data2txt | baseless | logo                         |   0.571 |    0.524 |     0.613 |
| Data2txt | baseless | within                       |   0.615 |    0.572 |     0.662 |
| Data2txt | baseless | base_rate                    |   0.711 |    0.682 |     0.741 |
| Data2txt | baseless | logo_drop                    |  -0.191 |   -0.234 |    -0.153 |
| Data2txt | baseless | within_drop                  |  -0.146 |   -0.19  |    -0.1   |
| Data2txt | baseless | base_fraction                |   0.807 |    0.707 |     0.913 |
| Data2txt | conflict | standard                     |   0.808 |    0.779 |     0.835 |
| Data2txt | conflict | logo                         |   0.655 |    0.607 |     0.705 |
| Data2txt | conflict | within                       |   0.704 |    0.652 |     0.752 |
| Data2txt | conflict | base_rate                    |   0.751 |    0.721 |     0.777 |
| Data2txt | conflict | logo_drop                    |  -0.152 |   -0.193 |    -0.113 |
| Data2txt | conflict | within_drop                  |  -0.104 |   -0.153 |    -0.056 |
| Data2txt | conflict | base_fraction                |   0.814 |    0.739 |     0.892 |
| Data2txt | any      | standard                     |   0.846 |    0.813 |     0.875 |
| Data2txt | any      | logo                         |   0.615 |    0.548 |     0.673 |
| Data2txt | any      | within                       |   0.694 |    0.647 |     0.743 |
| Data2txt | any      | base_rate                    |   0.813 |    0.781 |     0.842 |
| Data2txt | any      | logo_drop                    |  -0.232 |   -0.285 |    -0.185 |
| Data2txt | any      | within_drop                  |  -0.152 |   -0.199 |    -0.105 |
| Data2txt | any      | base_fraction                |   0.903 |    0.84  |     0.973 |
| Data2txt | ratio    | logo_baseless_over_conflict  |   1.251 |    0.879 |     1.864 |
| Data2txt | gap      | logo_baseless_minus_conflict |  -0.038 |   -0.101 |     0.022 |
| QA       | baseless | standard                     |   0.763 |    0.714 |     0.81  |
| QA       | baseless | logo                         |   0.617 |    0.531 |     0.736 |
| QA       | baseless | within                       |   0.575 |    0.516 |     0.748 |
| QA       | baseless | base_rate                    |   0.647 |    0.607 |     0.684 |
| QA       | baseless | logo_drop                    |  -0.145 |   -0.226 |    -0.051 |
| QA       | baseless | within_drop                  |  -0.187 |   -0.24  |    -0.035 |
| QA       | baseless | base_fraction                |   0.559 |    0.41  |     0.733 |
| QA       | conflict | standard                     |   0.572 |    0.454 |     0.67  |
| QA       | conflict | logo                         |   0.494 |    0.364 |     0.576 |
| QA       | conflict | within                       |   0.579 |    0.442 |     0.671 |
| QA       | conflict | base_rate                    |   0.685 |    0.613 |     0.749 |
| QA       | conflict | logo_drop                    |  -0.077 |   -0.208 |     0.01  |
| QA       | conflict | within_drop                  |   0.008 |   -0.133 |     0.108 |
| QA       | conflict | base_fraction                |   2.58  |  -14.377 |    27.197 |
| QA       | any      | standard                     |   0.731 |    0.687 |     0.775 |
| QA       | any      | logo                         |   0.578 |    0.508 |     0.69  |
| QA       | any      | within                       |   0.556 |    0.487 |     0.717 |
| QA       | any      | base_rate                    |   0.68  |    0.644 |     0.715 |
| QA       | any      | logo_drop                    |  -0.154 |   -0.207 |    -0.056 |
| QA       | any      | within_drop                  |  -0.175 |   -0.237 |    -0.023 |
| QA       | any      | base_fraction                |   0.778 |    0.611 |     1.014 |
| QA       | ratio    | logo_baseless_over_conflict  |   1.882 |    0.409 |    12.394 |
| QA       | gap      | logo_baseless_minus_conflict |  -0.068 |   -0.167 |     0.106 |
| Summary  | baseless | standard                     |   0.591 |    0.542 |     0.643 |
| Summary  | baseless | logo                         |   0.445 |    0.381 |     0.6   |
| Summary  | baseless | within                       |   0.465 |    0.381 |     0.619 |
| Summary  | baseless | base_rate                    |   0.78  |    0.74  |     0.819 |
| Summary  | baseless | logo_drop                    |  -0.146 |   -0.194 |    -0.015 |
| Summary  | baseless | within_drop                  |  -0.126 |   -0.206 |     0.024 |
| Summary  | baseless | base_fraction                |   3.077 |    1.973 |     6.728 |
| Summary  | conflict | standard                     |   0.6   |    0.535 |     0.655 |
| Summary  | conflict | logo                         |   0.593 |    0.497 |     0.677 |
| Summary  | conflict | within                       |   0.615 |    0.512 |     0.682 |
| Summary  | conflict | base_rate                    |   0.689 |    0.641 |     0.742 |
| Summary  | conflict | logo_drop                    |  -0.007 |   -0.084 |     0.068 |
| Summary  | conflict | within_drop                  |   0.015 |   -0.076 |     0.089 |
| Summary  | conflict | base_fraction                |   1.89  |    1.096 |     5.338 |
| Summary  | any      | standard                     |   0.615 |    0.575 |     0.653 |
| Summary  | any      | logo                         |   0.556 |    0.484 |     0.637 |
| Summary  | any      | within                       |   0.574 |    0.503 |     0.649 |
| Summary  | any      | base_rate                    |   0.793 |    0.76  |     0.826 |
| Summary  | any      | logo_drop                    |  -0.059 |   -0.12  |     0.011 |
| Summary  | any      | within_drop                  |  -0.041 |   -0.113 |     0.03  |
| Summary  | any      | base_fraction                |   2.548 |    1.898 |     3.814 |
| Summary  | ratio    | logo_baseless_over_conflict  |  20.506 |    0.334 |    53.1   |
| Summary  | gap      | logo_baseless_minus_conflict |  -0.139 |   -0.226 |     0.029 |
