# A short test for β that works across populations

Items: stated prior (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9) × one signal of accuracy (0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.97) for or against H. People: each study's fitted `llo_strategy_mix` with person-specific α and β (β at the study value and ± τ_β); σ, shortcut shares, lapses and rounding at the study's values. Reliability = 1 − posterior var(β)/τ_β², with α estimated alongside and the study's spreads as the prior. 14 studies (Tappin excluded).

*Calibrated*: the model takes the strategy mixture as exactly right and so overstates reliability. Each study's predicted error variance is scaled by k = (error variance implied by its observed split-half reliability) / (Fisher error variance of its own items at its own length); a study without split-half gets the median k. k by study: augenblick2025/1a 4.0, augenblick2025/1b 4.5, augenblick2025/2 3.9, buser2018/main 1.9, dickinson2025/study2 2.8, enke_graeber2023/A_beliefs 1.6, enke_graeber2023/A_beliefs_default 0.8, enke_graeber2023/B_beliefs 1.6, hill2017/exp1 0.6, hill2017/exp2 1.1, powell2022/main 3.1, xie_hayes2022/expt1 0.4, xie_hayes2022/expt2 0.3, xie_hayes2022/expt3 0.4.

## The robust test (30 trials, each item at most 2×)

| item | prior | signal accuracy | evidence | times |
|---|---|---|---|---|
| p0.1_forH_0.97 | 0.1 | 0.97 | for H | 1 |
| p0.1_againstH_0.97 | 0.1 | 0.97 | against H | 1 |
| p0.2_forH_0.97 | 0.2 | 0.97 | for H | 2 |
| p0.2_againstH_0.97 | 0.2 | 0.97 | against H | 2 |
| p0.3_forH_0.97 | 0.3 | 0.97 | for H | 2 |
| p0.3_againstH_0.97 | 0.3 | 0.97 | against H | 2 |
| p0.4_forH_0.97 | 0.4 | 0.97 | for H | 2 |
| p0.4_againstH_0.97 | 0.4 | 0.97 | against H | 2 |
| p0.5_forH_0.97 | 0.5 | 0.97 | for H | 2 |
| p0.5_againstH_0.97 | 0.5 | 0.97 | against H | 2 |
| p0.6_forH_0.97 | 0.6 | 0.97 | for H | 2 |
| p0.6_againstH_0.97 | 0.6 | 0.97 | against H | 2 |
| p0.7_forH_0.97 | 0.7 | 0.97 | for H | 2 |
| p0.7_againstH_0.97 | 0.7 | 0.97 | against H | 2 |
| p0.8_forH_0.97 | 0.8 | 0.97 | for H | 2 |
| p0.8_againstH_0.97 | 0.8 | 0.97 | against H | 2 |

Composition: median signal accuracy 0.97; 100% of trials at 90% or more; priors 0.1–0.8; evidence against the prior on 43% of trials, with it on 43%, prior 50% on 13%.

## The robust, signals ≤ 90% test (30 trials, each item at most 2×)

| item | prior | signal accuracy | evidence | times |
|---|---|---|---|---|
| p0.1_forH_0.9 | 0.1 | 0.90 | for H | 1 |
| p0.1_againstH_0.9 | 0.1 | 0.90 | against H | 1 |
| p0.2_forH_0.9 | 0.2 | 0.90 | for H | 2 |
| p0.2_againstH_0.9 | 0.2 | 0.90 | against H | 2 |
| p0.3_forH_0.9 | 0.3 | 0.90 | for H | 2 |
| p0.3_againstH_0.9 | 0.3 | 0.90 | against H | 2 |
| p0.4_forH_0.9 | 0.4 | 0.90 | for H | 2 |
| p0.4_againstH_0.9 | 0.4 | 0.90 | against H | 2 |
| p0.5_forH_0.9 | 0.5 | 0.90 | for H | 2 |
| p0.5_againstH_0.9 | 0.5 | 0.90 | against H | 2 |
| p0.6_forH_0.9 | 0.6 | 0.90 | for H | 2 |
| p0.6_againstH_0.9 | 0.6 | 0.90 | against H | 2 |
| p0.7_forH_0.9 | 0.7 | 0.90 | for H | 2 |
| p0.7_againstH_0.9 | 0.7 | 0.90 | against H | 2 |
| p0.8_forH_0.9 | 0.8 | 0.90 | for H | 2 |
| p0.8_againstH_0.9 | 0.8 | 0.90 | against H | 2 |

Composition: median signal accuracy 0.90; 100% of trials at 90% or more; priors 0.1–0.8; evidence against the prior on 43% of trials, with it on 43%, prior 50% on 13%.

## Predicted reliability of β by design

Model and calibrated; worst and median study.

| design | trials | model worst | model median | calibrated worst | calibrated median | worst study (calibrated) |
|---|---|---|---|---|---|---|
| robust (worst study) | 30 | 0.49 | 0.96 | 0.74 | 0.94 | xie_hayes2022/expt2 |
| robust, signals ≤ 90% | 30 | 0.28 | 0.92 | 0.54 | 0.87 | xie_hayes2022/expt2 |
| best on average | 30 | 0.49 | 0.96 | 0.74 | 0.94 | xie_hayes2022/expt2 |
| whole grid evenly | 30 | 0.25 | 0.90 | 0.49 | 0.85 | xie_hayes2022/expt2 |
| mixed 75/90/97%, priors 20–80% | 30 | 0.33 | 0.93 | 0.59 | 0.89 | xie_hayes2022/expt2 |
| 75% signals, all priors | 30 | 0.09 | 0.74 | 0.22 | 0.64 | xie_hayes2022/expt2 |
| study's own items | 30 | 0.57 | 0.81 | 0.53 | 0.77 | augenblick2025/2 |
| robust (worst study) | 15 | 0.32 | 0.94 | 0.59 | 0.88 | xie_hayes2022/expt2 |
| robust, signals ≤ 90% | 15 | 0.16 | 0.86 | 0.36 | 0.78 | xie_hayes2022/expt2 |
| best on average | 15 | 0.32 | 0.94 | 0.59 | 0.88 | xie_hayes2022/expt2 |
| whole grid evenly | 15 | 0.14 | 0.82 | 0.33 | 0.74 | xie_hayes2022/expt2 |
| mixed 75/90/97%, priors 20–80% | 15 | 0.20 | 0.88 | 0.42 | 0.81 | xie_hayes2022/expt2 |
| 75% signals, all priors | 15 | 0.05 | 0.58 | 0.13 | 0.47 | xie_hayes2022/expt2 |
| study's own items | 15 | 0.41 | 0.69 | 0.36 | 0.64 | augenblick2025/2 |
| robust (worst study) | 20 | 0.39 | 0.95 | 0.65 | 0.91 | xie_hayes2022/expt2 |
| robust, signals ≤ 90% | 20 | 0.21 | 0.89 | 0.43 | 0.82 | xie_hayes2022/expt2 |
| best on average | 20 | 0.39 | 0.95 | 0.65 | 0.91 | xie_hayes2022/expt2 |
| whole grid evenly | 20 | 0.18 | 0.86 | 0.39 | 0.79 | xie_hayes2022/expt2 |
| mixed 75/90/97%, priors 20–80% | 20 | 0.24 | 0.90 | 0.49 | 0.85 | xie_hayes2022/expt2 |
| 75% signals, all priors | 20 | 0.06 | 0.65 | 0.16 | 0.54 | xie_hayes2022/expt2 |
| study's own items | 20 | 0.48 | 0.75 | 0.43 | 0.70 | augenblick2025/2 |

### Calibrated reliability by study (30 trials)

| study | 75% signals, all priors | best on average | mixed 75/90/97%, priors 20–80% | robust (worst study) | robust, signals ≤ 90% | study's own items | whole grid evenly |
|---|---|---|---|---|---|---|---|
| augenblick2025/1a | 0.43 | 0.87 | 0.79 | 0.87 | 0.76 | 0.63 | 0.70 |
| augenblick2025/1b | 0.84 | 0.95 | 0.94 | 0.95 | 0.95 | 0.80 | 0.92 |
| augenblick2025/2 | 0.94 | 0.99 | 0.99 | 0.99 | 0.99 | 0.53 | 0.98 |
| buser2018/main | 0.80 | 0.98 | 0.95 | 0.98 | 0.94 | 0.69 | 0.93 |
| dickinson2025/study2 | 0.84 | 0.98 | 0.96 | 0.98 | 0.95 | 0.80 | 0.94 |
| enke_graeber2023/A_beliefs | 0.61 | 0.94 | 0.89 | 0.94 | 0.86 | 0.80 | 0.84 |
| enke_graeber2023/A_beliefs_default | 0.35 | 0.84 | 0.73 | 0.84 | 0.68 | 0.82 | 0.64 |
| enke_graeber2023/B_beliefs | 0.35 | 0.83 | 0.71 | 0.83 | 0.67 | 0.74 | 0.63 |
| hill2017/exp1 | 0.71 | 0.93 | 0.90 | 0.93 | 0.90 | 0.69 | 0.86 |
| hill2017/exp2 | 0.63 | 0.90 | 0.85 | 0.90 | 0.85 | 0.60 | 0.81 |
| powell2022/main | 0.64 | 0.94 | 0.90 | 0.94 | 0.88 | 0.75 | 0.85 |
| xie_hayes2022/expt1 | 0.94 | 0.99 | 0.98 | 0.99 | 0.98 | 0.92 | 0.97 |
| xie_hayes2022/expt2 | 0.22 | 0.74 | 0.59 | 0.74 | 0.54 | 0.87 | 0.49 |
| xie_hayes2022/expt3 | 0.32 | 0.81 | 0.69 | 0.81 | 0.65 | 0.79 | 0.60 |

## Simulation check of the robust test

300 simulated people per study answer the robust test. *Model estimate*: β by the strategy-mix likelihood with the population's other parameters (MAP); *regression*: per-person Huber regression of reported on prior log-odds and log LR. Reliability = squared correlation with true β (rank correlation converted for the regression).

| study | predicted (model, uncalibrated) | model estimate | regression |
|---|---|---|---|
| augenblick2025/1a | 0.96 | 0.95 | 0.77 |
| augenblick2025/1b | 0.99 | 0.99 | 0.79 |
| augenblick2025/2 | 1.00 | 1.00 | 0.97 |
| buser2018/main | 0.99 | 0.98 | 0.93 |
| dickinson2025/study2 | 0.99 | 0.99 | 0.95 |
| enke_graeber2023/A_beliefs | 0.96 | 0.95 | 0.84 |
| enke_graeber2023/A_beliefs_default | 0.80 | 0.79 | 0.76 |
| enke_graeber2023/B_beliefs | 0.89 | 0.85 | 0.77 |
| hill2017/exp1 | 0.89 | 0.87 | 0.47 |
| hill2017/exp2 | 0.91 | 0.89 | 0.59 |
| powell2022/main | 0.98 | 0.98 | 0.85 |
| xie_hayes2022/expt1 | 0.97 | 0.93 | 0.95 |
| xie_hayes2022/expt2 | 0.49 | 0.47 | 0.39 |
| xie_hayes2022/expt3 | 0.60 | 0.59 | 0.55 |
