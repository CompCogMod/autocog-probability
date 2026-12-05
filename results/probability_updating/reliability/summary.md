# Reliability of individual updating weights

Per-person weights from regressing reported log-odds on prior log-odds and log LR (no intercept; Huber regression; reports clipped to 1–99%). β = evidence weight (1 = Bayes, < 1 = conservative), α = prior weight. τ = between-person SD (Paule-Mandel random-effects estimate, which gives poorly identified people little weight); SE = a typical person's standard error (median). *Reliability* follows evid-reasoning's definition, 1 − mean posterior variance / τ²; *split-half* is the Spearman-Brown corrected correlation of odd- and even-trial estimates (rank correlation converted to Pearson's), and *split-half at 30* steps it up to 30 trials. The model-based figure assumes the linear fit is right; split-half also counts item differences between halves (different statements, evidence strengths), so the truth for a new test is probably between the two. Each person's residual scale is shrunk toward the study's (5 trials' worth); people whose SE is over 5× the study median (near-collinear designs) are left out and counted. Projections assume more trials of the same kind, with SE² ∝ 1/n. Studies marked † are not used for conclusions (see the note column).

## Evidence weight β

| study | people | not identified | trials/person | mean β | τ | SE | reliability | split-half | rel. at 20 | rel. at 30 | split-half at 30 | trials for .8 | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| augenblick2025/1a | 552 | 0 | 19 | 0.54 | 0.32 | 0.09 | 0.91 | 0.52 | 0.93 | 0.95 | 0.63 | 6 |  |
| augenblick2025/1b | 497 | 3 | 15 | 0.87 | 0.32 | 0.11 | 0.86 | 0.67 | 0.92 | 0.94 | 0.80 | 7 |  |
| augenblick2025/2 | 495 | 5 | 16 | 0.71 | 0.39 | 0.25 | 0.65 | 0.37 | 0.75 | 0.82 | 0.53 | 27 |  |
| buser2018/main | 297 | 0 | 18 | 0.35 | 0.23 | 0.13 | 0.73 | 0.57 | 0.79 | 0.85 | 0.69 | 21 |  |
| dickinson2025/study2 | 494 | 9 | 16 | 0.46 | 0.55 | 0.15 | 0.89 | 0.68 | 0.94 | 0.96 | 0.80 | 5 |  |
| enke_graeber2023/A_beliefs | 500 | 0 | 12 | 0.35 | 0.34 | 0.14 | 0.81 | 0.62 | 0.90 | 0.93 | 0.80 | 9 |  |
| enke_graeber2023/A_beliefs_default | 108 | 0 | 12 | 0.20 | 0.17 | 0.09 | 0.74 | 0.65 | 0.86 | 0.90 | 0.82 | 13 |  |
| enke_graeber2023/B_beliefs | 975 | 2 | 6 | 0.39 | 0.28 | 0.18 | 0.68 | – | 0.89 | 0.92 | – | 10 |  |
| hill2017/exp1 | 957 | 25 | 12 | 0.68 | 1.08 | 0.31 | 0.87 | 0.47 | 0.95 | 0.97 | 0.69 | 4 |  |
| hill2017/exp2 | 381 | 12 | 8 | 0.81 | 1.12 | 0.45 | 0.81 | 0.29 | 0.94 | 0.96 | 0.60 | 5 |  |
| powell2022/main | 186 | 0 | 20 | 0.53 | 0.27 | 0.08 | 0.92 | 0.67 | 0.93 | 0.95 | 0.76 | 6 |  |
| tappin2020/S1† | 492 | 0 | 16 | 1.19 | 1.55 | 0.40 | 0.91 | 0.64 | 0.95 | 0.97 | 0.77 | 4 | memory confound |
| tappin2020/S2† | 937 | 53 | 16 | 0.25 | 0.25 | 0.19 | 0.60 | 0.37 | 0.70 | 0.77 | 0.53 | 35 | memory confound |
| xie_hayes2022/expt1 | 338 | 0 | 6 | 0.81 | 0.68 | 0.33 | 0.80 | 0.69 | 0.93 | 0.96 | 0.92 | 6 |  |
| xie_hayes2022/expt2 | 200 | 0 | 8 | 0.26 | 0.08 | 0.06 | 0.61 | 0.65 | 0.82 | 0.87 | 0.87 | 18 |  |
| xie_hayes2022/expt3 | 200 | 0 | 14 | 0.30 | 0.12 | 0.07 | 0.71 | 0.65 | 0.82 | 0.87 | 0.80 | 18 |  |

## Prior weight α (studies where priors vary within a person)

| study | people | mean α | τ | SE | reliability | split-half | rel. at 30 | split-half at 30 | trials for .8 |
|---|---|---|---|---|---|---|---|---|---|
| augenblick2025/1b | 497 | 0.93 | 0.29 | 0.14 | 0.78 | 0.59 | 0.90 | 0.74 | 14 |
| augenblick2025/2 | 493 | 0.78 | 0.33 | 0.11 | 0.85 | 0.76 | 0.94 | 0.86 | 7 |
| buser2018/main | 297 | 0.87 | 0.17 | 0.10 | 0.73 | 0.39 | 0.84 | 0.52 | 23 |
| dickinson2025/study2 | 497 | 0.88 | 0.19 | 0.08 | 0.82 | 0.32 | 0.92 | 0.47 | 11 |
| enke_graeber2023/A_beliefs | 497 | 0.51 | 0.40 | 0.14 | 0.86 | 0.55 | 0.96 | 0.75 | 5 |
| enke_graeber2023/A_beliefs_default | 108 | 0.70 | 0.28 | 0.11 | 0.82 | 0.62 | 0.94 | 0.80 | 7 |
| enke_graeber2023/B_beliefs | 972 | 0.43 | 0.45 | 0.40 | 0.52 | – | 0.86 | – | 19 |
| hill2017/exp1 | 963 | 0.73 | 0.34 | 0.14 | 0.81 | 0.38 | 0.93 | 0.61 | 8 |
| hill2017/exp2 | 379 | 0.63 | 0.40 | 0.21 | 0.74 | 0.30 | 0.93 | 0.61 | 9 |
| powell2022/main | 186 | 0.97 | 0.04 | 0.04 | 0.52 | 0.07 | 0.62 | 0.10 | 72 |
| tappin2020/S1† | 490 | 0.51 | 0.41 | 0.19 | 0.79 | 0.68 | 0.90 | 0.80 | 13 |
| tappin2020/S2† | 986 | 0.69 | 0.28 | 0.16 | 0.73 | 0.54 | 0.86 | 0.69 | 20 |
| xie_hayes2022/expt1 | 338 | 0.88 | 0.65 | 0.15 | 0.92 | 0.90 | 0.99 | 0.98 | 1 |
| xie_hayes2022/expt2 | 200 | 0.80 | 0.49 | 0.17 | 0.88 | 0.91 | 0.97 | 0.98 | 4 |
| xie_hayes2022/expt3 | 200 | 0.70 | 0.59 | 0.20 | 0.88 | 0.74 | 0.95 | 0.86 | 6 |

## Shortcuts as traits

On trials where the shortcut's answer differs from the other strategies' answers by more than 5 points. *ICC*: intraclass correlation of the 0/1 shortcut indicator within people (0 = everyone equally likely). *r with β*: correlation across people between their shortcut rate and their β from all trials, and from trials without that shortcut.

| study | shortcut | trials | rate | people who ever use it | ICC | split-half | r with β (all trials) | r with β (without it) |
|---|---|---|---|---|---|---|---|---|
| augenblick2025/1b | repeat | 3489 | 0.029 | 0.12 | 0.25 | 0.69 | -0.18 | -0.16 |
| augenblick2025/1b | evidence | 3489 | 0.021 | 0.07 | 0.29 | 0.78 | 0.05 | 0.03 |
| augenblick2025/1b | half | 3496 | 0.028 | 0.16 | 0.06 | 0.33 | -0.22 | -0.19 |
| augenblick2025/2 | repeat | 3913 | 0.054 | 0.30 | 0.03 | 0.13 | -0.08 | -0.00 |
| augenblick2025/2 | evidence | 1615 | 0.008 | 0.03 | 0.02 | -0.02 | -0.07 | -0.02 |
| augenblick2025/2 | half | 1939 | 0.019 | 0.05 | 0.27 | 0.47 | -0.06 | -0.03 |
| buser2018/main | repeat | 3899 | 0.270 | 0.83 | 0.20 | 0.80 | -0.11 | 0.22 |
| buser2018/main | evidence | 3759 | 0.060 | 0.49 | 0.04 | 0.33 | 0.10 | -0.01 |
| buser2018/main | half | 4248 | 0.055 | 0.53 | 0.04 | 0.58 | -0.03 | -0.01 |
| dickinson2025/study2 | repeat | 6782 | 0.417 | 0.89 | 0.30 | 0.90 | -0.15 | 0.26 |
| dickinson2025/study2 | evidence | 6669 | 0.008 | 0.10 | 0.01 | 0.02 | 0.10 | 0.08 |
| dickinson2025/study2 | half | 7089 | 0.021 | 0.22 | 0.05 | 0.44 | 0.13 | 0.11 |
| enke_graeber2023/A_beliefs | repeat | 3380 | 0.217 | 0.53 | 0.42 | 0.85 | -0.30 | -0.23 |
| enke_graeber2023/A_beliefs | evidence | 3170 | 0.060 | 0.26 | 0.13 | 0.47 | 0.27 | 0.23 |
| enke_graeber2023/A_beliefs | half | 4134 | 0.068 | 0.32 | 0.18 | 0.67 | -0.02 | 0.04 |
| enke_graeber2023/A_beliefs_default | repeat | 860 | 0.265 | 0.74 | 0.25 | 0.80 | -0.50 | -0.44 |
| enke_graeber2023/A_beliefs_default | evidence | 678 | 0.041 | 0.18 | 0.15 | 0.40 | 0.20 | 0.18 |
| enke_graeber2023/A_beliefs_default | half | 1160 | 0.013 | 0.13 | 0.00 | 0.09 | 0.20 | 0.19 |
| enke_graeber2023/B_beliefs | repeat | 2054 | 0.159 | 0.26 | 0.31 | 0.49 | -0.13 | -0.05 |
| enke_graeber2023/B_beliefs | evidence | 1540 | 0.162 | 0.24 | 0.31 | 0.57 | 0.09 | 0.01 |
| enke_graeber2023/B_beliefs | half | 2584 | 0.033 | 0.07 | 0.19 | 0.32 | -0.08 | -0.05 |
| hill2017/exp1 | repeat | 9596 | 0.594 | 0.94 | 0.23 | 0.80 | 0.01 | 0.18 |
| hill2017/exp1 | evidence | 9537 | 0.013 | 0.10 | 0.10 | 0.61 | -0.03 | -0.04 |
| hill2017/exp1 | half | 9941 | 0.044 | 0.30 | 0.11 | 0.52 | -0.01 | -0.01 |
| hill2017/exp2 | repeat | 2556 | 0.514 | 0.87 | 0.23 | 0.70 | 0.00 | 0.12 |
| hill2017/exp2 | evidence | 2539 | 0.015 | 0.09 | 0.14 | 0.39 | -0.04 | -0.05 |
| hill2017/exp2 | half | 2658 | 0.052 | 0.28 | 0.13 | 0.39 | -0.01 | 0.01 |
| powell2022/main | repeat | 3056 | 0.376 | 0.96 | 0.19 | 0.78 | -0.74 | -0.26 |
| powell2022/main | evidence | 2688 | 0.002 | 0.03 | -0.00 | -0.02 | 0.08 | 0.06 |
| powell2022/main | half | 2874 | 0.039 | 0.39 | 0.03 | 0.27 | 0.23 | 0.23 |
| tappin2020/S1† | repeat | 6265 | 0.106 | 0.54 | 0.20 | 0.77 | 0.06 | 0.12 |
| tappin2020/S1† | evidence | 6195 | 0.008 | 0.08 | 0.19 | 0.82 | -0.11 | -0.12 |
| tappin2020/S1† | half | 6519 | 0.017 | 0.17 | 0.07 | 0.55 | -0.10 | -0.08 |
| tappin2020/S2† | repeat | 11029 | 0.092 | 0.52 | 0.13 | 0.54 | -0.09 | -0.00 |
| tappin2020/S2† | evidence | 9533 | 0.013 | 0.11 | 0.02 | 0.09 | 0.06 | 0.03 |
| tappin2020/S2† | half | 11259 | 0.024 | 0.21 | 0.07 | 0.43 | -0.02 | -0.01 |
| xie_hayes2022/expt1 | repeat | 1471 | 0.026 | 0.08 | 0.02 | 0.75 | -0.14 | 0.01 |
| xie_hayes2022/expt1 | evidence | 1424 | 0.000 | 0.00 | – | – | – | – |
| xie_hayes2022/expt1 | half | 1585 | 0.068 | 0.16 | 0.47 | 0.85 | -0.06 | 0.01 |
| xie_hayes2022/expt2 | repeat | 1072 | 0.075 | 0.34 | 0.01 | -0.24 | 0.08 | 0.08 |
| xie_hayes2022/expt2 | evidence | 1030 | 0.013 | 0.07 | -0.02 | -0.06 | -0.21 | -0.23 |
| xie_hayes2022/expt2 | half | 1131 | 0.009 | 0.04 | 0.13 | 0.69 | 0.04 | 0.04 |
| xie_hayes2022/expt3 | repeat | 1420 | 0.000 | 0.00 | – | – | – | – |
| xie_hayes2022/expt3 | evidence | 1420 | 0.000 | 0.00 | – | – | – | – |
| xie_hayes2022/expt3 | half | 1620 | 0.078 | 0.29 | 0.27 | 0.82 | -0.14 | -0.12 |
