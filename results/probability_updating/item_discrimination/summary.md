# Item discrimination for the evidence weight β

Items answered by at least 30 people, with informative evidence (|log LR| > 0.1). *Discrimination*: rank correlation across people between the signed update on the item, sign(log LR) × (reported log-odds − α_rest × prior log-odds), and β from the person's other trials, with α_rest partialled out where α is fitted (α_rest and β_rest share estimation error). *Model info*: Fisher information about β in one answer, under the study's fitted `llo_strategy_mix` (shortcuts and lapses carry none); in the tables below, relative to the study's most informative item. Studies marked † are not used for conclusions.

## By study

| study | items | people/item | median discrimination | IQR | model info vs discrimination (rank r) |
|---|---|---|---|---|---|
| augenblick2025/1a | 197 | 37 | 0.23 | 0.11–0.36 | 0.35 |
| augenblick2025/1b | 48 | 126 | 0.34 | 0.19–0.48 | 0.84 |
| augenblick2025/2 | 60 | 53 | 0.15 | 0.03–0.31 | 0.13 |
| buser2018/main | 36 | 148 | 0.31 | 0.18–0.37 | 0.13 |
| dickinson2025/study2 | 32 | 252 | 0.26 | 0.17–0.37 | 0.22 |
| enke_graeber2023/A_beliefs | 28 | 44 | 0.33 | 0.18–0.44 | 0.23 |
| enke_graeber2023/B_beliefs | 49 | 84 | 0.26 | 0.14–0.33 | 0.40 |
| hill2017/exp1 | 56 | 230 | 0.23 | 0.18–0.31 | -0.36 |
| hill2017/exp2 | 33 | 86 | 0.20 | 0.14–0.29 | 0.02 |
| powell2022/main | 20 | 180 | 0.25 | 0.20–0.32 | 0.56 |
| tappin2020/S1† | 32 | 246 | 0.30 | 0.24–0.38 | -0.28 |
| tappin2020/S2† | 47 | 44 | 0.12 | -0.01–0.26 | 0.14 |
| xie_hayes2022/expt1 | 36 | 54 | 0.36 | 0.21–0.55 | 0.07 |
| xie_hayes2022/expt2 | 32 | 45 | 0.17 | 0.04–0.25 | 0.21 |
| xie_hayes2022/expt3 | 25 | 95 | 0.19 | 0.08–0.29 | 0.24 |

## Evidence strength |log LR|

Median over studies of each study's people-weighted mean.

| bin | studies | items | discrimination | model info |
|---|---|---|---|---|
| < 0.5 | 6 | 175 | 0.17 | 0.02 |
| 0.5–1 | 9 | 175 | 0.23 | 0.08 |
| 1–1.5 | 7 | 173 | 0.26 | 0.47 |
| 1.5–2.2 | 8 | 65 | 0.27 | 0.27 |
| > 2.2 | 5 | 49 | 0.33 | 0.64 |

## Prior extremity |prior log-odds|

Median over studies of each study's people-weighted mean.

| bin | studies | items | discrimination | model info |
|---|---|---|---|---|
| 50% | 8 | 272 | 0.29 | 0.35 |
| about 30–70% | 5 | 112 | 0.26 | 0.25 |
| about 15–30% / 70–85% | 10 | 88 | 0.22 | 0.34 |
| beyond 15% / 85% | 9 | 172 | 0.24 | 0.32 |

## Evidence against or with the prior (share of answers where it agrees)

Median over studies of each study's people-weighted mean.

| bin | studies | items | discrimination | model info |
|---|---|---|---|---|
| mostly against | 11 | 90 | 0.11 | 0.40 |
| mixed / prior 50% | 12 | 414 | 0.27 | 0.40 |
| mostly with | 10 | 140 | 0.29 | 0.28 |

## Extremity of the Bayesian answer |log-odds|

Median over studies of each study's people-weighted mean.

| bin | studies | items | discrimination | model info |
|---|---|---|---|---|
| within 27–73% | 10 | 242 | 0.20 | 0.10 |
| 12–27% / 73–88% | 13 | 161 | 0.28 | 0.30 |
| 5–12% / 88–95% | 12 | 106 | 0.24 | 0.42 |
| beyond 5% / 95% | 11 | 135 | 0.27 | 0.57 |

## Repeat-the-prior rate on the item

Median over studies of each study's people-weighted mean.

| bin | studies | items | discrimination | model info |
|---|---|---|---|---|
| < 5% | 8 | 225 | 0.20 | 0.27 |
| 5–15% | 10 | 141 | 0.27 | 0.27 |
| 15–35% | 11 | 157 | 0.24 | 0.26 |
| > 35% | 11 | 121 | 0.19 | 0.16 |

## Features together

Discrimination regressed on the item features, within study (study means removed), weighted by people; 644 items from 13 studies. Coefficients per SD of the feature; 95% interval from a bootstrap over studies.

| feature | coefficient | 95% interval |
|---|---|---|
| abs_llr | +0.029 | -0.006 to +0.066 |
| prior_extremity | -0.026 | -0.066 to -0.005 |
| confirms | +0.027 | -0.008 to +0.084 |
| bayes_extremity | +0.026 | -0.015 to +0.070 |
| repeat_rate | -0.006 | -0.019 to +0.008 |

## Model view of candidate items

Each study's fitted `llo_strategy_mix` scores a grid of items (prior × one signal; negative log LR = evidence against H). Information about β relative to the study's best grid item; median and minimum over studies.

| prior | log LR | accuracy | median relative info | worst study |
|---|---|---|---|---|
| 0.1 | +3.40 | 0.97 | 0.99 | 0.86 |
| 0.9 | -3.40 | 0.97 | 0.99 | 0.86 |
| 0.8 | -3.40 | 0.97 | 0.99 | 0.92 |
| 0.2 | +3.40 | 0.97 | 0.99 | 0.92 |
| 0.7 | -3.40 | 0.97 | 0.97 | 0.64 |
| 0.3 | +3.40 | 0.97 | 0.97 | 0.64 |
| 0.4 | +3.40 | 0.97 | 0.97 | 0.69 |
| 0.6 | -3.40 | 0.97 | 0.97 | 0.69 |
| 0.5 | -3.40 | 0.97 | 0.94 | 0.57 |
| 0.5 | +3.40 | 0.97 | 0.94 | 0.57 |
| 0.4 | -3.40 | 0.97 | 0.90 | 0.52 |
| 0.6 | +3.40 | 0.97 | 0.90 | 0.52 |

Median relative information by evidence strength (over priors and studies): |log LR| 0.20: 0.00, |log LR| 0.40: 0.01, |log LR| 0.69: 0.04, |log LR| 1.10: 0.10, |log LR| 1.39: 0.16, |log LR| 1.79: 0.27, |log LR| 2.20: 0.41, |log LR| 2.77: 0.64, |log LR| 3.40: 0.96.
