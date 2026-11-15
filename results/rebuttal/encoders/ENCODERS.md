# Encoder intervals (paired video bootstrap)

| encoder        |   seed | condition     | quantity         |   point |   ci_low |   ci_high |
|:---------------|-------:|:--------------|:-----------------|--------:|---------:|----------:|
| deberta512     |     42 | standard      | fabrication      |   0.879 |    0.867 |     0.89  |
| deberta512     |     42 | standard      | omission         |   0.914 |    0.892 |     0.933 |
| deberta512     |     42 | standard      | distortion       |   0.888 |    0.87  |     0.906 |
| deberta512     |     42 | standard      | ANY              |   0.85  |    0.823 |     0.877 |
| deberta512     |     42 | loso_mean     | drop_fabrication |  -0.114 |   -0.127 |    -0.102 |
| deberta512     |     42 | loso_mean     | drop_omission    |  -0.023 |   -0.042 |    -0.002 |
| deberta512     |     42 | loso_mean     | drop_distortion  |  -0.047 |   -0.065 |    -0.029 |
| deberta512     |     42 | loso_mean     | drop_ANY         |  -0.107 |   -0.135 |    -0.079 |
| deberta512     |     42 | loso_mean     | ratio            |   2.428 |    1.777 |     3.887 |
| deberta512     |     42 | loso_mean     | gap              |  -0.079 |   -0.1   |    -0.061 |
| deberta512     |     42 | loso_Claude   | drop_fabrication |   0.011 |   -0.003 |     0.023 |
| deberta512     |     42 | loso_Claude   | drop_omission    |  -0.044 |   -0.065 |    -0.021 |
| deberta512     |     42 | loso_Claude   | drop_distortion  |  -0.057 |   -0.078 |    -0.037 |
| deberta512     |     42 | loso_Claude   | drop_ANY         |   0.065 |    0.03  |     0.097 |
| deberta512     |     42 | loso_Claude   | ratio            |  -0.186 |   -0.463 |     0.046 |
| deberta512     |     42 | loso_Claude   | gap              |   0.061 |    0.039 |     0.082 |
| deberta512     |     42 | loso_GPT      | drop_fabrication |  -0.151 |   -0.17  |    -0.134 |
| deberta512     |     42 | loso_GPT      | drop_omission    |   0.021 |    0.003 |     0.042 |
| deberta512     |     42 | loso_GPT      | drop_distortion  |  -0.046 |   -0.064 |    -0.025 |
| deberta512     |     42 | loso_GPT      | drop_ANY         |  -0.164 |   -0.196 |    -0.135 |
| deberta512     |     42 | loso_GPT      | ratio            |   3.311 |    2.312 |     5.977 |
| deberta512     |     42 | loso_GPT      | gap              |  -0.139 |   -0.163 |    -0.116 |
| deberta512     |     42 | loso_Gemini   | drop_fabrication |  -0.202 |   -0.218 |    -0.187 |
| deberta512     |     42 | loso_Gemini   | drop_omission    |  -0.045 |   -0.066 |    -0.024 |
| deberta512     |     42 | loso_Gemini   | drop_distortion  |  -0.038 |   -0.057 |    -0.02  |
| deberta512     |     42 | loso_Gemini   | drop_ANY         |  -0.221 |   -0.255 |    -0.187 |
| deberta512     |     42 | loso_Gemini   | ratio            |   4.463 |    3.046 |     7.606 |
| deberta512     |     42 | loso_Gemini   | gap              |  -0.161 |   -0.183 |    -0.139 |
| deberta512     |     42 | strict_mean   | drop_fabrication |  -0.161 |   -0.178 |    -0.144 |
| deberta512     |     42 | strict_mean   | drop_omission    |  -0.073 |   -0.091 |    -0.056 |
| deberta512     |     42 | strict_mean   | drop_distortion  |  -0.092 |   -0.108 |    -0.076 |
| deberta512     |     42 | strict_mean   | drop_ANY         |  -0.21  |   -0.25  |    -0.168 |
| deberta512     |     42 | strict_mean   | ratio            |   1.747 |    1.447 |     2.144 |
| deberta512     |     42 | strict_mean   | gap              |  -0.078 |   -0.1   |    -0.055 |
| deberta512     |     42 | strict_Claude | drop_fabrication |   0.002 |   -0.016 |     0.019 |
| deberta512     |     42 | strict_Claude | drop_omission    |  -0.094 |   -0.126 |    -0.062 |
| deberta512     |     42 | strict_Claude | drop_distortion  |  -0.099 |   -0.129 |    -0.069 |
| deberta512     |     42 | strict_Claude | drop_ANY         |  -0.235 |   -0.33  |    -0.132 |
| deberta512     |     42 | strict_Claude | ratio            |  -0.021 |   -0.198 |     0.143 |
| deberta512     |     42 | strict_Claude | gap              |   0.099 |    0.067 |     0.126 |
| deberta512     |     42 | strict_GPT    | drop_fabrication |  -0.25  |   -0.292 |    -0.213 |
| deberta512     |     42 | strict_GPT    | drop_omission    |  -0.021 |   -0.043 |    -0.002 |
| deberta512     |     42 | strict_GPT    | drop_distortion  |  -0.122 |   -0.157 |    -0.091 |
| deberta512     |     42 | strict_GPT    | drop_ANY         |  -0.173 |   -0.219 |    -0.125 |
| deberta512     |     42 | strict_GPT    | ratio            |   2.056 |    1.532 |     2.889 |
| deberta512     |     42 | strict_GPT    | gap              |  -0.178 |   -0.228 |    -0.138 |
| deberta512     |     42 | strict_Gemini | drop_fabrication |  -0.234 |   -0.267 |    -0.206 |
| deberta512     |     42 | strict_Gemini | drop_omission    |  -0.105 |   -0.136 |    -0.077 |
| deberta512     |     42 | strict_Gemini | drop_distortion  |  -0.055 |   -0.077 |    -0.036 |
| deberta512     |     42 | strict_Gemini | drop_ANY         |  -0.222 |   -0.298 |    -0.151 |
| deberta512     |     42 | strict_Gemini | ratio            |   2.236 |    1.675 |     3.104 |
| deberta512     |     42 | strict_Gemini | gap              |  -0.154 |   -0.188 |    -0.119 |
| deberta512     |     43 | standard      | fabrication      |   0.883 |    0.873 |     0.894 |
| deberta512     |     43 | standard      | omission         |   0.924 |    0.904 |     0.942 |
| deberta512     |     43 | standard      | distortion       |   0.892 |    0.874 |     0.909 |
| deberta512     |     43 | standard      | ANY              |   0.859 |    0.834 |     0.884 |
| deberta512     |     43 | loso_mean     | drop_fabrication |  -0.126 |   -0.138 |    -0.114 |
| deberta512     |     43 | loso_mean     | drop_omission    |  -0.03  |   -0.047 |    -0.012 |
| deberta512     |     43 | loso_mean     | drop_distortion  |  -0.065 |   -0.082 |    -0.048 |
| deberta512     |     43 | loso_mean     | drop_ANY         |  -0.151 |   -0.177 |    -0.126 |
| deberta512     |     43 | loso_mean     | ratio            |   1.931 |    1.548 |     2.594 |
| deberta512     |     43 | loso_mean     | gap              |  -0.078 |   -0.097 |    -0.06  |
| deberta512     |     43 | loso_Claude   | drop_fabrication |   0.002 |   -0.011 |     0.015 |
| deberta512     |     43 | loso_Claude   | drop_omission    |  -0.057 |   -0.076 |    -0.037 |
| deberta512     |     43 | loso_Claude   | drop_distortion  |  -0.07  |   -0.089 |    -0.051 |
| deberta512     |     43 | loso_Claude   | drop_ANY         |   0.001 |   -0.038 |     0.039 |
| deberta512     |     43 | loso_Claude   | ratio            |  -0.028 |   -0.231 |     0.15  |
| deberta512     |     43 | loso_Claude   | gap              |   0.065 |    0.046 |     0.085 |
| deberta512     |     43 | loso_GPT      | drop_fabrication |  -0.173 |   -0.192 |    -0.154 |
| deberta512     |     43 | loso_GPT      | drop_omission    |   0.017 |   -0     |     0.036 |
| deberta512     |     43 | loso_GPT      | drop_distortion  |  -0.078 |   -0.098 |    -0.06  |
| deberta512     |     43 | loso_GPT      | drop_ANY         |  -0.196 |   -0.227 |    -0.166 |
| deberta512     |     43 | loso_GPT      | ratio            |   2.203 |    1.762 |     2.905 |
| deberta512     |     43 | loso_GPT      | gap              |  -0.142 |   -0.165 |    -0.119 |
| deberta512     |     43 | loso_Gemini   | drop_fabrication |  -0.207 |   -0.222 |    -0.193 |
| deberta512     |     43 | loso_Gemini   | drop_omission    |  -0.05  |   -0.068 |    -0.03  |
| deberta512     |     43 | loso_Gemini   | drop_distortion  |  -0.047 |   -0.064 |    -0.029 |
| deberta512     |     43 | loso_Gemini   | drop_ANY         |  -0.259 |   -0.295 |    -0.224 |
| deberta512     |     43 | loso_Gemini   | ratio            |   4.13  |    3.032 |     5.832 |
| deberta512     |     43 | loso_Gemini   | gap              |  -0.158 |   -0.18  |    -0.138 |
| deberta512     |     43 | strict_mean   | drop_fabrication |  -0.156 |   -0.173 |    -0.14  |
| deberta512     |     43 | strict_mean   | drop_omission    |  -0.092 |   -0.111 |    -0.074 |
| deberta512     |     43 | strict_mean   | drop_distortion  |  -0.089 |   -0.104 |    -0.074 |
| deberta512     |     43 | strict_mean   | drop_ANY         |  -0.174 |   -0.204 |    -0.145 |
| deberta512     |     43 | strict_mean   | ratio            |   1.697 |    1.356 |     2.013 |
| deberta512     |     43 | strict_mean   | gap              |  -0.066 |   -0.086 |    -0.043 |
| deberta512     |     43 | strict_Claude | drop_fabrication |   0.005 |   -0.014 |     0.022 |
| deberta512     |     43 | strict_Claude | drop_omission    |  -0.101 |   -0.138 |    -0.069 |
| deberta512     |     43 | strict_Claude | drop_distortion  |  -0.099 |   -0.134 |    -0.068 |
| deberta512     |     43 | strict_Claude | drop_ANY         |  -0.148 |   -0.2   |    -0.097 |
| deberta512     |     43 | strict_Claude | ratio            |  -0.052 |   -0.234 |     0.121 |
| deberta512     |     43 | strict_Claude | gap              |   0.105 |    0.075 |     0.135 |
| deberta512     |     43 | strict_GPT    | drop_fabrication |  -0.243 |   -0.28  |    -0.205 |
| deberta512     |     43 | strict_GPT    | drop_omission    |  -0.029 |   -0.054 |    -0.007 |
| deberta512     |     43 | strict_GPT    | drop_distortion  |  -0.092 |   -0.123 |    -0.067 |
| deberta512     |     43 | strict_GPT    | drop_ANY         |  -0.187 |   -0.235 |    -0.139 |
| deberta512     |     43 | strict_GPT    | ratio            |   2.628 |    1.95  |     3.639 |
| deberta512     |     43 | strict_GPT    | gap              |  -0.182 |   -0.227 |    -0.141 |
| deberta512     |     43 | strict_Gemini | drop_fabrication |  -0.232 |   -0.263 |    -0.204 |
| deberta512     |     43 | strict_Gemini | drop_omission    |  -0.147 |   -0.178 |    -0.119 |
| deberta512     |     43 | strict_Gemini | drop_distortion  |  -0.076 |   -0.098 |    -0.055 |
| deberta512     |     43 | strict_Gemini | drop_ANY         |  -0.187 |   -0.261 |    -0.124 |
| deberta512     |     43 | strict_Gemini | ratio            |   1.579 |    1.255 |     2.004 |
| deberta512     |     43 | strict_Gemini | gap              |  -0.12  |   -0.156 |    -0.086 |
| deberta512     |     44 | standard      | fabrication      |   0.877 |    0.865 |     0.888 |
| deberta512     |     44 | standard      | omission         |   0.883 |    0.853 |     0.908 |
| deberta512     |     44 | standard      | distortion       |   0.868 |    0.85  |     0.887 |
| deberta512     |     44 | standard      | ANY              |   0.835 |    0.809 |     0.864 |
| deberta512     |     44 | loso_mean     | drop_fabrication |  -0.115 |   -0.127 |    -0.103 |
| deberta512     |     44 | loso_mean     | drop_omission    |   0.021 |   -0.003 |     0.048 |
| deberta512     |     44 | loso_mean     | drop_distortion  |  -0.026 |   -0.045 |    -0.009 |
| deberta512     |     44 | loso_mean     | drop_ANY         |  -0.115 |   -0.146 |    -0.086 |
| deberta512     |     44 | loso_mean     | ratio            |   4.347 |    2.579 |    13.094 |
| deberta512     |     44 | loso_mean     | gap              |  -0.112 |   -0.137 |    -0.09  |
| deberta512     |     44 | loso_Claude   | drop_fabrication |  -0.003 |   -0.016 |     0.009 |
| deberta512     |     44 | loso_Claude   | drop_omission    |   0.01  |   -0.016 |     0.038 |
| deberta512     |     44 | loso_Claude   | drop_distortion  |  -0.041 |   -0.062 |    -0.021 |
| deberta512     |     44 | loso_Claude   | drop_ANY         |  -0.001 |   -0.049 |     0.042 |
| deberta512     |     44 | loso_Claude   | ratio            |   0.081 |   -0.255 |     0.453 |
| deberta512     |     44 | loso_Claude   | gap              |   0.012 |   -0.012 |     0.035 |
| deberta512     |     44 | loso_GPT      | drop_fabrication |  -0.142 |   -0.161 |    -0.123 |
| deberta512     |     44 | loso_GPT      | drop_omission    |   0.056 |    0.031 |     0.083 |
| deberta512     |     44 | loso_GPT      | drop_distortion  |  -0.025 |   -0.045 |    -0.006 |
| deberta512     |     44 | loso_GPT      | drop_ANY         |  -0.161 |   -0.194 |    -0.127 |
| deberta512     |     44 | loso_GPT      | ratio            |   5.568 |    3.096 |    22.825 |
| deberta512     |     44 | loso_GPT      | gap              |  -0.157 |   -0.185 |    -0.13  |
| deberta512     |     44 | loso_Gemini   | drop_fabrication |  -0.2   |   -0.215 |    -0.186 |
| deberta512     |     44 | loso_Gemini   | drop_omission    |  -0.003 |   -0.029 |     0.024 |
| deberta512     |     44 | loso_Gemini   | drop_distortion  |  -0.013 |   -0.031 |     0.007 |
| deberta512     |     44 | loso_Gemini   | drop_ANY         |  -0.183 |   -0.22  |    -0.15  |
| deberta512     |     44 | loso_Gemini   | ratio            |  15.687 |    5.952 |   148.601 |
| deberta512     |     44 | loso_Gemini   | gap              |  -0.193 |   -0.22  |    -0.169 |
| deberta512     |     44 | strict_mean   | drop_fabrication |  -0.167 |   -0.186 |    -0.149 |
| deberta512     |     44 | strict_mean   | drop_omission    |  -0.063 |   -0.077 |    -0.05  |
| deberta512     |     44 | strict_mean   | drop_distortion  |  -0.101 |   -0.116 |    -0.087 |
| deberta512     |     44 | strict_mean   | drop_ANY         |  -0.187 |   -0.229 |    -0.145 |
| deberta512     |     44 | strict_mean   | ratio            |   1.65  |    1.379 |     1.968 |
| deberta512     |     44 | strict_mean   | gap              |  -0.085 |   -0.106 |    -0.063 |
| deberta512     |     44 | strict_Claude | drop_fabrication |   0.003 |   -0.017 |     0.022 |
| deberta512     |     44 | strict_Claude | drop_omission    |  -0.083 |   -0.118 |    -0.051 |
| deberta512     |     44 | strict_Claude | drop_distortion  |  -0.103 |   -0.136 |    -0.072 |
| deberta512     |     44 | strict_Claude | drop_ANY         |  -0.125 |   -0.203 |    -0.044 |
| deberta512     |     44 | strict_Claude | ratio            |  -0.029 |   -0.218 |     0.171 |
| deberta512     |     44 | strict_Claude | gap              |   0.096 |    0.061 |     0.129 |
| deberta512     |     44 | strict_GPT    | drop_fabrication |  -0.277 |   -0.319 |    -0.236 |
| deberta512     |     44 | strict_GPT    | drop_omission    |  -0.029 |   -0.054 |    -0.006 |
| deberta512     |     44 | strict_GPT    | drop_distortion  |  -0.151 |   -0.183 |    -0.121 |
| deberta512     |     44 | strict_GPT    | drop_ANY         |  -0.253 |   -0.312 |    -0.189 |
| deberta512     |     44 | strict_GPT    | ratio            |   1.835 |    1.477 |     2.323 |
| deberta512     |     44 | strict_GPT    | gap              |  -0.187 |   -0.231 |    -0.143 |
| deberta512     |     44 | strict_Gemini | drop_fabrication |  -0.228 |   -0.261 |    -0.197 |
| deberta512     |     44 | strict_Gemini | drop_omission    |  -0.078 |   -0.103 |    -0.055 |
| deberta512     |     44 | strict_Gemini | drop_distortion  |  -0.051 |   -0.071 |    -0.032 |
| deberta512     |     44 | strict_Gemini | drop_ANY         |  -0.184 |   -0.268 |    -0.114 |
| deberta512     |     44 | strict_Gemini | ratio            |   2.944 |    2.18  |     4.141 |
| deberta512     |     44 | strict_Gemini | gap              |  -0.164 |   -0.199 |    -0.129 |
| modernbert1280 |     42 | standard      | fabrication      |   0.874 |    0.864 |     0.885 |
| modernbert1280 |     42 | standard      | omission         |   0.867 |    0.837 |     0.893 |
| modernbert1280 |     42 | standard      | distortion       |   0.83  |    0.809 |     0.85  |
| modernbert1280 |     42 | standard      | ANY              |   0.833 |    0.805 |     0.862 |
| modernbert1280 |     42 | loso_mean     | drop_fabrication |  -0.21  |   -0.223 |    -0.198 |
| modernbert1280 |     42 | loso_mean     | drop_omission    |  -0.132 |   -0.157 |    -0.103 |
| modernbert1280 |     42 | loso_mean     | drop_distortion  |  -0.163 |   -0.184 |    -0.141 |
| modernbert1280 |     42 | loso_mean     | drop_ANY         |  -0.31  |   -0.348 |    -0.271 |
| modernbert1280 |     42 | loso_mean     | ratio            |   1.29  |    1.138 |     1.492 |
| modernbert1280 |     42 | loso_mean     | gap              |  -0.062 |   -0.087 |    -0.039 |
| modernbert1280 |     42 | loso_Claude   | drop_fabrication |  -0.026 |   -0.04  |    -0.012 |
| modernbert1280 |     42 | loso_Claude   | drop_omission    |  -0.069 |   -0.097 |    -0.038 |
| modernbert1280 |     42 | loso_Claude   | drop_distortion  |  -0.126 |   -0.15  |    -0.102 |
| modernbert1280 |     42 | loso_Claude   | drop_ANY         |  -0.345 |   -0.43  |    -0.257 |
| modernbert1280 |     42 | loso_Claude   | ratio            |   0.207 |    0.094 |     0.329 |
| modernbert1280 |     42 | loso_Claude   | gap              |   0.071 |    0.043 |     0.097 |
| modernbert1280 |     42 | loso_GPT      | drop_fabrication |  -0.26  |   -0.281 |    -0.239 |
| modernbert1280 |     42 | loso_GPT      | drop_omission    |  -0.037 |   -0.065 |    -0.007 |
| modernbert1280 |     42 | loso_GPT      | drop_distortion  |  -0.095 |   -0.118 |    -0.07  |
| modernbert1280 |     42 | loso_GPT      | drop_ANY         |  -0.241 |   -0.274 |    -0.208 |
| modernbert1280 |     42 | loso_GPT      | ratio            |   2.747 |    2.191 |     3.678 |
| modernbert1280 |     42 | loso_GPT      | gap              |  -0.194 |   -0.226 |    -0.165 |
| modernbert1280 |     42 | loso_Gemini   | drop_fabrication |  -0.344 |   -0.359 |    -0.329 |
| modernbert1280 |     42 | loso_Gemini   | drop_omission    |  -0.29  |   -0.318 |    -0.257 |
| modernbert1280 |     42 | loso_Gemini   | drop_distortion  |  -0.267 |   -0.29  |    -0.245 |
| modernbert1280 |     42 | loso_Gemini   | drop_ANY         |  -0.346 |   -0.383 |    -0.308 |
| modernbert1280 |     42 | loso_Gemini   | ratio            |   1.186 |    1.068 |     1.334 |
| modernbert1280 |     42 | loso_Gemini   | gap              |  -0.065 |   -0.094 |    -0.038 |
| modernbert1280 |     42 | strict_mean   | drop_fabrication |  -0.202 |   -0.22  |    -0.184 |
| modernbert1280 |     42 | strict_mean   | drop_omission    |  -0.093 |   -0.109 |    -0.077 |
| modernbert1280 |     42 | strict_mean   | drop_distortion  |  -0.12  |   -0.135 |    -0.103 |
| modernbert1280 |     42 | strict_mean   | drop_ANY         |  -0.188 |   -0.229 |    -0.153 |
| modernbert1280 |     42 | strict_mean   | ratio            |   1.687 |    1.451 |     1.998 |
| modernbert1280 |     42 | strict_mean   | gap              |  -0.096 |   -0.118 |    -0.074 |
| modernbert1280 |     42 | strict_Claude | drop_fabrication |  -0.034 |   -0.058 |    -0.011 |
| modernbert1280 |     42 | strict_Claude | drop_omission    |  -0.107 |   -0.143 |    -0.072 |
| modernbert1280 |     42 | strict_Claude | drop_distortion  |  -0.15  |   -0.18  |    -0.117 |
| modernbert1280 |     42 | strict_Claude | drop_ANY         |  -0.1   |   -0.17  |    -0.047 |
| modernbert1280 |     42 | strict_Claude | ratio            |   0.228 |    0.078 |     0.399 |
| modernbert1280 |     42 | strict_Claude | gap              |   0.094 |    0.058 |     0.128 |
| modernbert1280 |     42 | strict_GPT    | drop_fabrication |  -0.313 |   -0.348 |    -0.276 |
| modernbert1280 |     42 | strict_GPT    | drop_omission    |  -0.022 |   -0.047 |     0.001 |
| modernbert1280 |     42 | strict_GPT    | drop_distortion  |  -0.114 |   -0.144 |    -0.084 |
| modernbert1280 |     42 | strict_GPT    | drop_ANY         |  -0.295 |   -0.344 |    -0.245 |
| modernbert1280 |     42 | strict_GPT    | ratio            |   2.75  |    2.116 |     3.804 |
| modernbert1280 |     42 | strict_GPT    | gap              |  -0.245 |   -0.287 |    -0.203 |
| modernbert1280 |     42 | strict_Gemini | drop_fabrication |  -0.259 |   -0.293 |    -0.226 |
| modernbert1280 |     42 | strict_Gemini | drop_omission    |  -0.15  |   -0.185 |    -0.121 |
| modernbert1280 |     42 | strict_Gemini | drop_distortion  |  -0.095 |   -0.121 |    -0.071 |
| modernbert1280 |     42 | strict_Gemini | drop_ANY         |  -0.17  |   -0.248 |    -0.101 |
| modernbert1280 |     42 | strict_Gemini | ratio            |   1.726 |    1.423 |     2.156 |
| modernbert1280 |     42 | strict_Gemini | gap              |  -0.136 |   -0.17  |    -0.103 |

# Across seeds

| encoder        | condition     | quantity         |    mean |      std |   count |
|:---------------|:--------------|:-----------------|--------:|---------:|--------:|
| deberta512     | loso_Claude   | drop_ANY         |  0.0219 |   0.0372 |       3 |
| deberta512     | loso_Claude   | drop_distortion  | -0.0562 |   0.0144 |       3 |
| deberta512     | loso_Claude   | drop_fabrication |  0.0031 |   0.0071 |       3 |
| deberta512     | loso_Claude   | drop_omission    | -0.0303 |   0.0353 |       3 |
| deberta512     | loso_Claude   | gap              |  0.0463 |   0.0295 |       3 |
| deberta512     | loso_Claude   | ratio            | -0.0443 |   0.1346 |       3 |
| deberta512     | loso_GPT      | drop_ANY         | -0.1737 |   0.0194 |       3 |
| deberta512     | loso_GPT      | drop_distortion  | -0.0498 |   0.0267 |       3 |
| deberta512     | loso_GPT      | drop_fabrication | -0.1551 |   0.016  |       3 |
| deberta512     | loso_GPT      | drop_omission    |  0.0313 |   0.0216 |       3 |
| deberta512     | loso_GPT      | gap              | -0.1459 |   0.0096 |       3 |
| deberta512     | loso_GPT      | ratio            |  3.6941 |   1.715  |       3 |
| deberta512     | loso_Gemini   | drop_ANY         | -0.2211 |   0.038  |       3 |
| deberta512     | loso_Gemini   | drop_distortion  | -0.0327 |   0.0178 |       3 |
| deberta512     | loso_Gemini   | drop_fabrication | -0.2033 |   0.0033 |       3 |
| deberta512     | loso_Gemini   | drop_omission    | -0.0328 |   0.0259 |       3 |
| deberta512     | loso_Gemini   | gap              | -0.1705 |   0.0192 |       3 |
| deberta512     | loso_Gemini   | ratio            |  8.0935 |   6.5779 |       3 |
| deberta512     | loso_mean     | drop_ANY         | -0.1243 |   0.0236 |       3 |
| deberta512     | loso_mean     | drop_distortion  | -0.0462 |   0.0194 |       3 |
| deberta512     | loso_mean     | drop_fabrication | -0.1184 |   0.0065 |       3 |
| deberta512     | loso_mean     | drop_omission    | -0.0106 |   0.0276 |       3 |
| deberta512     | loso_mean     | gap              | -0.09   |   0.0194 |       3 |
| deberta512     | loso_mean     | ratio            |  2.9022 |   1.2754 |       3 |
| deberta512     | standard      | ANY              |  0.8479 |   0.012  |       3 |
| deberta512     | standard      | distortion       |  0.8825 |   0.0127 |       3 |
| deberta512     | standard      | fabrication      |  0.8794 |   0.0033 |       3 |
| deberta512     | standard      | omission         |  0.9068 |   0.0216 |       3 |
| deberta512     | strict_Claude | drop_ANY         | -0.1695 |   0.058  |       3 |
| deberta512     | strict_Claude | drop_distortion  | -0.1001 |   0.0021 |       3 |
| deberta512     | strict_Claude | drop_fabrication |  0.0034 |   0.0016 |       3 |
| deberta512     | strict_Claude | drop_omission    | -0.0927 |   0.0093 |       3 |
| deberta512     | strict_Claude | gap              |  0.0999 |   0.0049 |       3 |
| deberta512     | strict_Claude | ratio            | -0.0341 |   0.0158 |       3 |
| deberta512     | strict_GPT    | drop_ANY         | -0.2042 |   0.0426 |       3 |
| deberta512     | strict_GPT    | drop_distortion  | -0.1216 |   0.0293 |       3 |
| deberta512     | strict_GPT    | drop_fabrication | -0.2564 |   0.018  |       3 |
| deberta512     | strict_GPT    | drop_omission    | -0.0263 |   0.0044 |       3 |
| deberta512     | strict_GPT    | gap              | -0.1825 |   0.0041 |       3 |
| deberta512     | strict_GPT    | ratio            |  2.1727 |   0.4092 |       3 |
| deberta512     | strict_Gemini | drop_ANY         | -0.1978 |   0.0211 |       3 |
| deberta512     | strict_Gemini | drop_distortion  | -0.0609 |   0.0136 |       3 |
| deberta512     | strict_Gemini | drop_fabrication | -0.2315 |   0.0029 |       3 |
| deberta512     | strict_Gemini | drop_omission    | -0.1097 |   0.0349 |       3 |
| deberta512     | strict_Gemini | gap              | -0.1462 |   0.0231 |       3 |
| deberta512     | strict_Gemini | ratio            |  2.2529 |   0.6827 |       3 |
| deberta512     | strict_mean   | drop_ANY         | -0.1905 |   0.0183 |       3 |
| deberta512     | strict_mean   | drop_distortion  | -0.0942 |   0.0064 |       3 |
| deberta512     | strict_mean   | drop_fabrication | -0.1615 |   0.0055 |       3 |
| deberta512     | strict_mean   | drop_omission    | -0.0762 |   0.0147 |       3 |
| deberta512     | strict_mean   | gap              | -0.0763 |   0.0098 |       3 |
| deberta512     | strict_mean   | ratio            |  1.6983 |   0.0483 |       3 |
| modernbert1280 | loso_Claude   | drop_ANY         | -0.345  | nan      |       1 |
| modernbert1280 | loso_Claude   | drop_distortion  | -0.126  | nan      |       1 |
| modernbert1280 | loso_Claude   | drop_fabrication | -0.0261 | nan      |       1 |
| modernbert1280 | loso_Claude   | drop_omission    | -0.0692 | nan      |       1 |
| modernbert1280 | loso_Claude   | gap              |  0.0714 | nan      |       1 |
| modernbert1280 | loso_Claude   | ratio            |  0.2074 | nan      |       1 |
| modernbert1280 | loso_GPT      | drop_ANY         | -0.2405 | nan      |       1 |
| modernbert1280 | loso_GPT      | drop_distortion  | -0.0945 | nan      |       1 |
| modernbert1280 | loso_GPT      | drop_fabrication | -0.2597 | nan      |       1 |
| modernbert1280 | loso_GPT      | drop_omission    | -0.0373 | nan      |       1 |
| modernbert1280 | loso_GPT      | gap              | -0.1938 | nan      |       1 |
| modernbert1280 | loso_GPT      | ratio            |  2.7467 | nan      |       1 |
| modernbert1280 | loso_Gemini   | drop_ANY         | -0.3456 | nan      |       1 |
| modernbert1280 | loso_Gemini   | drop_distortion  | -0.2672 | nan      |       1 |
| modernbert1280 | loso_Gemini   | drop_fabrication | -0.3436 | nan      |       1 |
| modernbert1280 | loso_Gemini   | drop_omission    | -0.2897 | nan      |       1 |
| modernbert1280 | loso_Gemini   | gap              | -0.0651 | nan      |       1 |
| modernbert1280 | loso_Gemini   | ratio            |  1.1861 | nan      |       1 |
| modernbert1280 | loso_mean     | drop_ANY         | -0.3104 | nan      |       1 |
| modernbert1280 | loso_mean     | drop_distortion  | -0.1626 | nan      |       1 |
| modernbert1280 | loso_mean     | drop_fabrication | -0.2098 | nan      |       1 |
| modernbert1280 | loso_mean     | drop_omission    | -0.1321 | nan      |       1 |
| modernbert1280 | loso_mean     | gap              | -0.0625 | nan      |       1 |
| modernbert1280 | loso_mean     | ratio            |  1.2905 | nan      |       1 |
| modernbert1280 | standard      | ANY              |  0.8331 | nan      |       1 |
| modernbert1280 | standard      | distortion       |  0.8295 | nan      |       1 |
| modernbert1280 | standard      | fabrication      |  0.8743 | nan      |       1 |
| modernbert1280 | standard      | omission         |  0.867  | nan      |       1 |
| modernbert1280 | strict_Claude | drop_ANY         | -0.0997 | nan      |       1 |
| modernbert1280 | strict_Claude | drop_distortion  | -0.1499 | nan      |       1 |
| modernbert1280 | strict_Claude | drop_fabrication | -0.0342 | nan      |       1 |
| modernbert1280 | strict_Claude | drop_omission    | -0.1074 | nan      |       1 |
| modernbert1280 | strict_Claude | gap              |  0.0945 | nan      |       1 |
| modernbert1280 | strict_Claude | ratio            |  0.2281 | nan      |       1 |
| modernbert1280 | strict_GPT    | drop_ANY         | -0.2952 | nan      |       1 |
| modernbert1280 | strict_GPT    | drop_distortion  | -0.1137 | nan      |       1 |
| modernbert1280 | strict_GPT    | drop_fabrication | -0.3128 | nan      |       1 |
| modernbert1280 | strict_GPT    | drop_omission    | -0.0217 | nan      |       1 |
| modernbert1280 | strict_GPT    | gap              | -0.2451 | nan      |       1 |
| modernbert1280 | strict_GPT    | ratio            |  2.7502 | nan      |       1 |
| modernbert1280 | strict_Gemini | drop_ANY         | -0.1697 | nan      |       1 |
| modernbert1280 | strict_Gemini | drop_distortion  | -0.0954 | nan      |       1 |
| modernbert1280 | strict_Gemini | drop_fabrication | -0.2586 | nan      |       1 |
| modernbert1280 | strict_Gemini | drop_omission    | -0.1498 | nan      |       1 |
| modernbert1280 | strict_Gemini | gap              | -0.136  | nan      |       1 |
| modernbert1280 | strict_Gemini | ratio            |  1.726  | nan      |       1 |
| modernbert1280 | strict_mean   | drop_ANY         | -0.1882 | nan      |       1 |
| modernbert1280 | strict_mean   | drop_distortion  | -0.1197 | nan      |       1 |
| modernbert1280 | strict_mean   | drop_fabrication | -0.2018 | nan      |       1 |
| modernbert1280 | strict_mean   | drop_omission    | -0.093  | nan      |       1 |
| modernbert1280 | strict_mean   | gap              | -0.0955 | nan      |       1 |
| modernbert1280 | strict_mean   | ratio            |  1.6868 | nan      |       1 |
