# Response times and probability distortion

Studies with per-trial response times. RT is adjusted for the subject's and the item's mean log RT, then split into thirds within each subject. Trials with RT ≤ 0.5 s are dropped. Weights come from regressing reported log-odds (answers clipped to 1–99%) on prior log-odds and log LR; 1 is Bayesian. *Spread* is the mean absolute deviation from that third's own fitted mean (probability scale), so it measures noise net of the mean distortion. *Wrong side*: answers on the other side of 50% from Bayes, among trials where Bayes is beyond 25% or 75%. *Repeat prior*: answers within 0.5 points of the prior despite informative evidence (|log LR| > 0.1). Where trial order is recorded, the RT adjustment also removes each trial position's mean.

## Slow minus fast thirds (95% bootstrap interval over subjects)

| study | weight on prior | weight on evidence | spread | exact 0/100 | wrong side | repeat prior |
|---|---|---|---|---|---|---|
| augenblick2025/1a | – | +0.060 [+0.010, +0.107] | -0.008 [-0.016, -0.001] | +0.000 [-0.004, +0.004] | -0.015 [-0.040, +0.012] | -0.058 [-0.077, -0.040] |
| augenblick2025/1b | +0.039 [-0.069, +0.154] | +0.008 [-0.045, +0.062] | -0.009 [-0.016, -0.003] | -0.004 [-0.010, +0.001] | +0.002 [-0.015, +0.016] | -0.014 [-0.023, -0.003] |
| enke_graeber2023/A_beliefs | +0.068 [-0.006, +0.139] | +0.073 [+0.021, +0.121] | -0.014 [-0.027, -0.003] | +0.002 [-0.001, +0.006] | -0.021 [-0.050, +0.007] | -0.025 [-0.048, -0.001] |
| hill2017/exp1 | -0.228 [-0.268, -0.188] | +0.228 [+0.126, +0.346] | +0.087 [+0.072, +0.100] | -0.001 [-0.009, +0.010] | +0.094 [+0.075, +0.113] | -0.170 [-0.193, -0.149] |
| tappin2020/S1 | -0.042 [-0.093, +0.016] | -0.507 [-0.670, -0.354] | -0.004 [-0.015, +0.007] | -0.040 [-0.056, -0.025] | +0.039 [+0.013, +0.067] | -0.012 [-0.027, +0.002] |
| tappin2020/S2 | -0.053 [-0.092, -0.013] | -0.057 [-0.100, -0.011] | +0.012 [+0.005, +0.019] | -0.015 [-0.024, -0.007] | +0.053 [+0.036, +0.070] | -0.019 [-0.028, -0.008] |
| tappin2020/control | -0.062 [-0.111, -0.011] | +0.000 [+0.000, +0.000] | +0.025 [+0.014, +0.034] | -0.026 [-0.038, -0.016] | +0.053 [+0.032, +0.073] | – |
| xie_hayes2022/expt2 | -0.038 [-0.165, +0.086] | -0.039 [-0.082, -0.002] | +0.012 [-0.011, +0.036] | +0.000 [+0.000, +0.000] | +0.014 [-0.021, +0.044] | +0.023 [-0.001, +0.050] |

## By RT third

| study | third | n | median RT (s) | weight on prior | weight on evidence | spread | exact 0/100 | wrong side | repeat prior |
|---|---|---|---|---|---|---|---|---|---|
| augenblick2025/1a | fast | 3864 | 18.0 | – | 0.363 | 0.120 | 0.004 | 0.101 | 0.133 |
| augenblick2025/1a | middle | 3312 | 26.5 | – | 0.411 | 0.115 | 0.004 | 0.105 | 0.076 |
| augenblick2025/1a | slow | 3312 | 46.5 | – | 0.424 | 0.112 | 0.004 | 0.086 | 0.075 |
| augenblick2025/1b | fast | 2500 | 24.0 | 0.942 | 0.825 | 0.087 | 0.008 | 0.035 | 0.038 |
| augenblick2025/1b | middle | 2500 | 35.2 | 0.974 | 0.807 | 0.085 | 0.006 | 0.053 | 0.022 |
| augenblick2025/1b | slow | 2500 | 60.0 | 0.981 | 0.833 | 0.078 | 0.004 | 0.037 | 0.024 |
| enke_graeber2023/A_beliefs | fast | 2000 | 13.0 | 0.467 | 0.253 | 0.167 | 0.003 | 0.154 | 0.229 |
| enke_graeber2023/A_beliefs | middle | 2000 | 18.0 | 0.513 | 0.282 | 0.161 | 0.004 | 0.156 | 0.223 |
| enke_graeber2023/A_beliefs | slow | 1999 | 31.0 | 0.535 | 0.327 | 0.153 | 0.005 | 0.133 | 0.204 |
| hill2017/exp1 | fast | 3921 | 4.4 | 0.657 | 0.720 | 0.146 | 0.062 | 0.082 | 0.631 |
| hill2017/exp1 | middle | 3844 | 5.6 | 0.558 | 0.824 | 0.180 | 0.068 | 0.110 | 0.564 |
| hill2017/exp1 | slow | 3761 | 9.1 | 0.429 | 0.948 | 0.233 | 0.061 | 0.176 | 0.462 |
| tappin2020/S1 | fast | 2952 | 3.8 | 0.374 | 1.327 | 0.217 | 0.137 | 0.180 | 0.107 |
| tappin2020/S1 | middle | 2460 | 5.1 | 0.326 | 1.242 | 0.225 | 0.117 | 0.206 | 0.093 |
| tappin2020/S1 | slow | 2460 | 7.8 | 0.332 | 0.820 | 0.213 | 0.097 | 0.220 | 0.095 |
| tappin2020/S2 | fast | 5948 | 3.8 | 0.516 | 0.274 | 0.147 | 0.055 | 0.121 | 0.110 |
| tappin2020/S2 | middle | 4960 | 5.2 | 0.520 | 0.222 | 0.153 | 0.044 | 0.149 | 0.100 |
| tappin2020/S2 | slow | 4960 | 7.9 | 0.463 | 0.217 | 0.160 | 0.041 | 0.174 | 0.091 |
| tappin2020/control | fast | 3011 | 4.0 | 0.567 | 0.000 | 0.114 | 0.073 | 0.045 | – |
| tappin2020/control | middle | 2510 | 5.5 | 0.545 | 0.000 | 0.126 | 0.061 | 0.073 | – |
| tappin2020/control | slow | 2510 | 8.5 | 0.505 | 0.000 | 0.139 | 0.047 | 0.098 | – |
| xie_hayes2022/expt2 | fast | 688 | 3.3 | 0.205 | 0.375 | 0.140 | 0.000 | 0.089 | 0.047 |
| xie_hayes2022/expt2 | middle | 600 | 3.8 | 0.178 | 0.347 | 0.143 | 0.000 | 0.092 | 0.052 |
| xie_hayes2022/expt2 | slow | 488 | 7.3 | 0.167 | 0.336 | 0.152 | 0.000 | 0.103 | 0.070 |

## Model fits by RT third

Fitted separately to each third (rounding stage included). For the Bayesian sampler, b is the implied Beta(b, b) correction, d N / (1 − 2d); the theory holds b fixed and lets N grow with time.

### bayesian_sampler

| study | third | NLL/trial | N | d | tau | epsilon | b_implied |
|---|---|---|---|---|---|---|---|
| augenblick2025/1a | fast | 3.264 | 200 | 0.062 | 0.0666 | 0.232 | 14.2 |
| augenblick2025/1a | middle | 3.372 | 200 | 0.0445 | 0.0542 | 0.241 | 9.76 |
| augenblick2025/1a | slow | 3.419 | 200 | 0.0612 | 0.0673 | 0.192 | 13.9 |
| augenblick2025/1b | fast | 3.057 | 47.8 | 0.0186 | 0.005 | 0.188 | 0.923 |
| augenblick2025/1b | middle | 3.220 | 200 | 0.0043 | 0.0104 | 0.31 | 0.875 |
| augenblick2025/1b | slow | 3.272 | 50 | 0.0031 | 0.005 | 0.157 | 0.158 |
| enke_graeber2023/A_beliefs | fast | 3.315 | 15 | 0.097 | 0.0812 | 0.399 | 1.81 |
| enke_graeber2023/A_beliefs | middle | 3.350 | 11.4 | 0.0748 | 0.0606 | 0.358 | 1 |
| enke_graeber2023/A_beliefs | slow | 3.373 | 13.1 | 0.0887 | 0.0726 | 0.333 | 1.41 |
| hill2017/exp1 | fast | 2.583 | 9.82 | 0.0094 | 0.005 | 0.212 | 0.0936 |
| hill2017/exp1 | middle | 2.774 | 4.24 | 0.0093 | 0.005 | 0.298 | 0.0402 |
| hill2017/exp1 | slow | 3.161 | 8.22 | 0.0097 | 0.0051 | 0.348 | 0.0811 |
| tappin2020/S1 | fast | 4.115 | 10.2 | 0.0062 | 0.0276 | 0.4 | 0.064 |
| tappin2020/S1 | middle | 4.196 | 10.3 | 0.0062 | 0.0244 | 0.457 | 0.0649 |
| tappin2020/S1 | slow | 4.272 | 7.71 | 0.0139 | 0.0349 | 0.459 | 0.11 |
| tappin2020/S2 | fast | 4.203 | 5.86 | 0.0835 | 0.09 | 0.234 | 0.587 |
| tappin2020/S2 | middle | 4.281 | 5.37 | 0.0977 | 0.0973 | 0.281 | 0.652 |
| tappin2020/S2 | slow | 4.310 | 22.2 | 0.153 | 0.155 | 0.3 | 4.88 |
| tappin2020/control | fast | 3.637 | 28 | 0.0044 | 0.0138 | 0.179 | 0.124 |
| tappin2020/control | middle | 3.773 | 27.6 | 0.0064 | 0.0123 | 0.24 | 0.179 |
| tappin2020/control | slow | 3.902 | 21.7 | 0.0119 | 0.0151 | 0.268 | 0.265 |
| xie_hayes2022/expt2 | fast | 3.573 | 40 | 0.0215 | 0.005 | 0.372 | 0.897 |
| xie_hayes2022/expt2 | middle | 3.503 | 13 | 0.0225 | 0.005 | 0.29 | 0.307 |
| xie_hayes2022/expt2 | slow | 3.622 | 13.1 | 0.0228 | 0.005 | 0.344 | 0.313 |

### llo_bias

| study | third | NLL/trial | alpha | beta | sigma | epsilon |
|---|---|---|---|---|---|---|
| augenblick2025/1a | fast | 3.339 | 2.11 | 0.922 | 0.279 | 0.341 |
| augenblick2025/1a | middle | 3.441 | 0.904 | 0.955 | 0.217 | 0.361 |
| augenblick2025/1a | slow | 3.490 | 0.4 | 0.942 | 0.263 | 0.319 |
| augenblick2025/1b | fast | 3.084 | 1 | 0.991 | 0.138 | 0.351 |
| augenblick2025/1b | middle | 3.234 | 0.999 | 0.994 | 0.134 | 0.346 |
| augenblick2025/1b | slow | 3.317 | 1 | 0.972 | 0.285 | 0.193 |
| enke_graeber2023/A_beliefs | fast | 3.192 | 0.877 | 0.345 | 0.654 | 0.358 |
| enke_graeber2023/A_beliefs | middle | 3.218 | 0.861 | 0.373 | 0.661 | 0.327 |
| enke_graeber2023/A_beliefs | slow | 3.243 | 0.841 | 0.378 | 0.675 | 0.291 |
| hill2017/exp1 | fast | 2.383 | 1 | 0.0024 | 0.05 | 0.351 |
| hill2017/exp1 | middle | 2.677 | 1 | 0.0066 | 0.05 | 0.417 |
| hill2017/exp1 | slow | 3.081 | 1 | 0.0056 | 0.05 | 0.521 |
| tappin2020/S1 | fast | 4.128 | 1 | 0.669 | 0.978 | 0.398 |
| tappin2020/S1 | middle | 4.208 | 1 | 0.674 | 0.997 | 0.447 |
| tappin2020/S1 | slow | 4.270 | 0.963 | 0.329 | 0.693 | 0.527 |
| tappin2020/S2 | fast | 4.004 | 0.968 | 0.178 | 0.739 | 0.245 |
| tappin2020/S2 | middle | 4.084 | 0.941 | 0.142 | 0.75 | 0.277 |
| tappin2020/S2 | slow | 4.144 | 0.919 | 0.152 | 0.669 | 0.347 |
| tappin2020/control | fast | 3.667 | 0.956 | 0.51 | 0.52 | 0.187 |
| tappin2020/control | middle | 3.786 | 0.942 | 1.28 | 0.519 | 0.236 |
| tappin2020/control | slow | 3.909 | 0.927 | 0.51 | 0.522 | 0.277 |
| xie_hayes2022/expt2 | fast | 3.696 | 0.876 | 0.302 | 1.2 | 0.154 |
| xie_hayes2022/expt2 | middle | 3.793 | 0.851 | 0.295 | 1.18 | 0.168 |
| xie_hayes2022/expt2 | slow | 3.879 | 0.741 | 0.289 | 1.21 | 0.177 |

### llo_repeat_prior

| study | third | NLL/trial | alpha | beta | sigma | rho | epsilon |
|---|---|---|---|---|---|---|---|
| augenblick2025/1a | fast | 3.263 | 1.76 | 0.961 | 0.219 | 0.155 | 0.328 |
| augenblick2025/1a | middle | 3.410 | 1.39 | 0.98 | 0.141 | 0.0824 | 0.399 |
| augenblick2025/1a | slow | 3.466 | 1.76 | 0.955 | 0.244 | 0.0664 | 0.308 |
| augenblick2025/1b | fast | 3.078 | 1 | 0.992 | 0.136 | 0.03 | 0.338 |
| augenblick2025/1b | middle | 3.232 | 0.999 | 0.994 | 0.134 | 0.0113 | 0.34 |
| augenblick2025/1b | slow | 3.314 | 0.999 | 0.972 | 0.294 | 0.0134 | 0.178 |
| enke_graeber2023/A_beliefs | fast | 3.120 | 0.769 | 0.508 | 0.69 | 0.233 | 0.333 |
| enke_graeber2023/A_beliefs | middle | 3.145 | 0.786 | 0.487 | 0.652 | 0.211 | 0.311 |
| enke_graeber2023/A_beliefs | slow | 3.187 | 0.772 | 0.478 | 0.684 | 0.17 | 0.274 |
| hill2017/exp1 | fast | 2.065 | 0.0914 | 1.73 | 2.89 | 0.625 | 0 |
| hill2017/exp1 | middle | 2.396 | 0.0133 | 1.38 | 2.87 | 0.562 | 0 |
| hill2017/exp1 | slow | 2.779 | 0 | 1.32 | 2.87 | 0.459 | 0 |
| tappin2020/S1 | fast | 4.118 | 0.991 | 0.819 | 1.12 | 0.0524 | 0.371 |
| tappin2020/S1 | middle | 4.198 | 0.994 | 0.779 | 1.08 | 0.0519 | 0.434 |
| tappin2020/S1 | slow | 4.252 | 0.965 | 0.435 | 0.816 | 0.0889 | 0.505 |
| tappin2020/S2 | fast | 3.981 | 0.96 | 0.199 | 0.793 | 0.067 | 0.232 |
| tappin2020/S2 | middle | 4.061 | 0.927 | 0.166 | 0.816 | 0.0709 | 0.259 |
| tappin2020/S2 | slow | 4.129 | 0.906 | 0.172 | 0.72 | 0.0619 | 0.332 |
| tappin2020/control | fast | 3.624 | 0.947 | 2.42 | 0.587 | 0.113 | 0.17 |
| tappin2020/control | middle | 3.758 | 0.928 | 1.33 | 0.582 | 0.0932 | 0.216 |
| tappin2020/control | slow | 3.869 | 0.908 | 2.42 | 0.602 | 0.115 | 0.252 |
| xie_hayes2022/expt2 | fast | 3.694 | 0.872 | 0.302 | 1.21 | 0.0122 | 0.152 |
| xie_hayes2022/expt2 | middle | 3.788 | 0.844 | 0.295 | 1.2 | 0.0229 | 0.165 |
| xie_hayes2022/expt2 | slow | 3.852 | 0.719 | 0.289 | 1.25 | 0.0574 | 0.168 |

### llo_sampler

| study | third | NLL/trial | alpha | beta | N | tau | epsilon |
|---|---|---|---|---|---|---|---|
| augenblick2025/1a | fast | 3.280 | 1.76 | 0.851 | 200 | 0.0634 | 0.246 |
| augenblick2025/1a | middle | 3.385 | 1.76 | 0.904 | 200 | 0.0483 | 0.265 |
| augenblick2025/1a | slow | 3.443 | 1.39 | 0.885 | 200 | 0.0622 | 0.22 |
| augenblick2025/1b | fast | 3.073 | 0.968 | 0.968 | 68 | 0.005 | 0.217 |
| augenblick2025/1b | middle | 3.228 | 0.984 | 0.969 | 68.8 | 0.005 | 0.209 |
| augenblick2025/1b | slow | 3.287 | 0.993 | 0.969 | 68.5 | 0.005 | 0.183 |
| enke_graeber2023/A_beliefs | fast | 3.232 | 0.792 | 0.36 | 18 | 0.0162 | 0.378 |
| enke_graeber2023/A_beliefs | middle | 3.259 | 0.808 | 0.394 | 22 | 0.0144 | 0.362 |
| enke_graeber2023/A_beliefs | slow | 3.276 | 0.811 | 0.405 | 22 | 0.0152 | 0.34 |
| hill2017/exp1 | fast | 2.699 | 1.04 | 0.0974 | 200 | 0.005 | 0.275 |
| hill2017/exp1 | middle | 2.940 | 1.04 | 0.0934 | 200 | 0.005 | 0.348 |
| hill2017/exp1 | slow | 3.282 | 1.04 | 0.104 | 200 | 0.005 | 0.456 |
| tappin2020/S1 | fast | 4.099 | 1.05 | 0.592 | 9.78 | 0.0276 | 0.389 |
| tappin2020/S1 | middle | 4.196 | 0.951 | 0.669 | 8.44 | 0.0365 | 0.416 |
| tappin2020/S1 | slow | 4.249 | 0.895 | 0.419 | 13.9 | 0.0266 | 0.475 |
| tappin2020/S2 | fast | 3.990 | 0.947 | 0.164 | 16 | 0.0252 | 0.248 |
| tappin2020/S2 | middle | 4.067 | 0.901 | 0.13 | 14.4 | 0.0257 | 0.265 |
| tappin2020/S2 | slow | 4.131 | 0.836 | 0.146 | 16.4 | 0.0226 | 0.333 |
| tappin2020/control | fast | 3.635 | 0.953 | 3 | 28 | 0.0153 | 0.173 |
| tappin2020/control | middle | 3.766 | 0.908 | 2.97 | 27.4 | 0.0143 | 0.224 |
| tappin2020/control | slow | 3.906 | 0.89 | 3 | 38.5 | 0.0515 | 0.264 |
| xie_hayes2022/expt2 | fast | 3.852 | 1.16 | 0.313 | 32 | 0.0219 | 0.32 |
| xie_hayes2022/expt2 | middle | 3.891 | 1.18 | 0.317 | 31.4 | 0.0322 | 0.299 |
| xie_hayes2022/expt2 | slow | 4.015 | 1.12 | 0.29 | 36 | 0.0206 | 0.405 |

### llo_strategy_mix

| study | third | NLL/trial | alpha | beta | sigma | rho_prior | rho_evidence | rho_half | epsilon |
|---|---|---|---|---|---|---|---|---|---|
| augenblick2025/1a | fast | 3.157 | 1.28 | 0.704 | 0.491 | 0.103 | 0.318 | 0.0065 | 0.209 |
| augenblick2025/1a | middle | 3.257 | 0.456 | 0.437 | 0.573 | 0.0151 | 0.374 | 0.0151 | 0.146 |
| augenblick2025/1a | slow | 3.348 | 2.21 | 0.822 | 0.419 | 0.0259 | 0.316 | 0.0204 | 0.23 |
| augenblick2025/1b | fast | 3.021 | 1.01 | 0.974 | 0.257 | 0.0268 | 0.133 | 0.0051 | 0.193 |
| augenblick2025/1b | middle | 3.184 | 1.01 | 0.973 | 0.249 | 0.0099 | 0.127 | 0 | 0.206 |
| augenblick2025/1b | slow | 3.264 | 1.02 | 0.976 | 0.292 | 0.0143 | 0.102 | 0 | 0.159 |
| enke_graeber2023/A_beliefs | fast | 3.043 | 0.815 | 0.433 | 0.684 | 0.18 | 0.108 | 0.0935 | 0.259 |
| enke_graeber2023/A_beliefs | middle | 3.092 | 0.816 | 0.44 | 0.615 | 0.19 | 0.121 | 0.0244 | 0.264 |
| enke_graeber2023/A_beliefs | slow | 3.158 | 0.792 | 0.429 | 0.662 | 0.159 | 0.088 | 0.0134 | 0.248 |
| hill2017/exp1 | fast | 2.006 | 0.0844 | 1.92 | 3.05 | 0.625 | 0.0166 | 0.0291 | 0 |
| hill2017/exp1 | middle | 2.293 | 0 | 3 | 1.61 | 0.664 | 0.0437 | 0.0542 | 0.158 |
| hill2017/exp1 | slow | 2.681 | 0 | 1.49 | 3.11 | 0.456 | 0.0372 | 0.0505 | 0 |
| tappin2020/S1 | fast | 4.128 | 0.583 | 1.45 | 1.92 | 0.0592 | 0.0005 | 0.0014 | 0.188 |
| tappin2020/S1 | middle | 4.198 | 0.995 | 0.782 | 1.09 | 0.0512 | 0.0026 | 0.0048 | 0.431 |
| tappin2020/S1 | slow | 4.252 | 0.967 | 0.436 | 0.818 | 0.0874 | 0.0036 | 0.0073 | 0.502 |
| tappin2020/S2 | fast | 3.978 | 0.964 | 0.195 | 0.793 | 0.0633 | 0.0063 | 0.013 | 0.225 |
| tappin2020/S2 | middle | 4.055 | 0.933 | 0.157 | 0.816 | 0.0667 | 0.0099 | 0.0164 | 0.249 |
| tappin2020/S2 | slow | 4.123 | 0.911 | 0.169 | 0.721 | 0.0576 | 0.0081 | 0.0202 | 0.321 |
| tappin2020/control | fast | 3.623 | 0.948 | 2.62 | 0.586 | 0.113 | 0.0029 | 0 | 0.169 |
| tappin2020/control | middle | 3.758 | 0.929 | 2.62 | 0.581 | 0.0928 | 0.001 | 0.002 | 0.216 |
| tappin2020/control | slow | 3.867 | 0.911 | 2.62 | 0.602 | 0.113 | 0.0126 | 0.0011 | 0.247 |
| xie_hayes2022/expt2 | fast | 3.685 | 0.868 | 0.301 | 1.22 | 0.0121 | 0.0109 | 0 | 0.135 |
| xie_hayes2022/expt2 | middle | 3.784 | 0.843 | 0.294 | 1.2 | 0.0226 | 0.0068 | 0 | 0.156 |
| xie_hayes2022/expt2 | slow | 3.837 | 0.725 | 0.288 | 1.25 | 0.045 | 0 | 0.0227 | 0.154 |

