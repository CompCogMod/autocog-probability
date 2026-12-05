# How many items, and how long?

Reliability of each person's β by test length, and time per item from studies that recorded response times. Produced by `main_probability_test_length.py`. Tappin et al. (2020) is left out (memory confound).

## Reliability by number of scoring items

Predicted under each of the 14 study populations (fitted `llo_strategy_mix`, calibrated to each study's observed split-half reliability, as in `main_probability_beta_test.py`). Each person's α, β and three shortcut shares (repeat-the-prior, evidence-only, 50%) are all estimated, as in the planned scoring; the shares' between-person spreads come from the shortcuts-as-traits analysis. Holding the shares at the study's values instead (as `main_probability_beta_test.py` does) changes no calibrated value by more than 0.03. Each mix keeps its proportions as it is shortened or lengthened. *Observed* is the existing studies' split-half reliability of β on their own items, projected by Spearman-Brown (median of 13 studies). The worst study is xie_hayes2022/expt2 for both mixes.

| items | pilot mix: median | pilot mix: worst | 97% only: median | 97% only: worst | observed: median |
|---|---|---|---|---|---|
| 10 | 0.76 | 0.36 | 0.83 | 0.49 | 0.57 |
| 12 | 0.79 | 0.40 | 0.86 | 0.53 | 0.61 |
| 15 | 0.83 | 0.45 | 0.88 | 0.59 | 0.67 |
| 18 | 0.85 | 0.50 | 0.90 | 0.63 | 0.70 |
| 20 | 0.86 | 0.52 | 0.91 | 0.65 | 0.73 |
| 25 | 0.89 | 0.58 | 0.92 | 0.70 | 0.77 |
| 30 | 0.90 | 0.62 | 0.94 | 0.74 | 0.80 |
| 35 | 0.92 | 0.66 | 0.94 | 0.77 | 0.82 |
| 40 | 0.93 | 0.69 | 0.95 | 0.79 | 0.84 |

Fewest items to reach a target:

| target | pilot mix | 97% only | observed (existing items) |
|---|---|---|---|
| median study ≥ 0.80 | 13 | 10 | 31 |
| median study ≥ 0.85 | 18 | 12 | >40 |
| median study ≥ 0.90 | 29 | 19 | >40 |
| worst study ≥ 0.70 | >40 | 25 | >40 |

Per-study values: `reliability_by_length.csv`, `observed_by_length.csv`. Figure: `reliability_by_length.png`.

## Telling evidence-only answers from a high β

On most 97% items the evidence-only answer (the source's accuracy) is close to the Bayesian answer, so on average the two look alike. The model still separates them because a shortcut answer is an exact value while an integrated answer is spread out by noise. Model-based (uncalibrated) reliability of each estimated parameter, median and worst study, and the posterior correlation between a person's β and evidence-only share (median study, largest in absolute value):

| mix | items | β | α | repeat-the-prior | evidence-only | 50% | corr(β, evidence-only) |
|---|---|---|---|---|---|---|---|
| pilot mix (97/90/75%) | 20 | 0.91 (0.27) | 0.64 (0.06) | 0.80 (0.10) | 0.25 (0.08) | 0.66 (0.05) | -0.02 (0.17) |
| pilot mix (97/90/75%) | 30 | 0.94 (0.36) | 0.72 (0.09) | 0.86 (0.14) | 0.33 (0.12) | 0.75 (0.08) | -0.02 (0.19) |
| 97% items only | 20 | 0.95 (0.39) | 0.60 (0.05) | 0.81 (0.13) | 0.26 (0.08) | 0.68 (0.06) | -0.02 (0.24) |
| 97% items only | 30 | 0.96 (0.49) | 0.69 (0.07) | 0.86 (0.18) | 0.34 (0.12) | 0.76 (0.09) | -0.03 (0.26) |

This rests on the model's assumption that evidence-only answers are exact. If people who neglect the base rate give approximately the source's accuracy (say 95 for a 97% source), those answers look like integration with a high β, and on 97% items only S01 and S12 (strong evidence against an extreme prior) would separate them.

## Time per item

Per-person mean seconds per item (trials capped at 300 s). *Whole page* timers include reading the problem; *response only* timers start after the problem is shown, so they are a floor.

| study | timer | people | trials each | median person (s) | 75th pct (s) | 90th pct (s) | first 3 trials, median person (s) | later trials, median person (s) |
|---|---|---|---|---|---|---|---|---|
| enke_graeber2023/A_beliefs | whole page | 500 | 12 | 23 | 34 | 49 | 26 | 20 |
| augenblick2025/1a | whole page | 552 | 19 | 35 | 52 | 76 | 44 | 32 |
| augenblick2025/1b | whole page | 500 | 15 | 45 | 64 | 91 | 57 | 41 |
| hill2017/exp1 | response only | 990 | 12 | 7 | 8 | 11 | 9 | 6 |
| dickinson2025/study2 | response only | 503 | 16 | 9 | 11 | 14 | 7 | 9 |
| xie_hayes2022/expt2 | response only | 205 | 9 | 5 | 7 | 12 | 7 | 4 |

## Projected session length

Minutes = fixed overhead (5.75 min: consent and instructions 2, 2 practice items 1, 2 check items 0.75, debrief and demographics 2) + items × seconds per item. The overhead is an assumption, not data.

| based on | items | median person | 75th pct | 90th pct |
|---|---|---|---|---|
| enke_graeber2023/A_beliefs | 10 | 10 | 11 | 14 |
| enke_graeber2023/A_beliefs | 15 | 11 | 14 | 18 |
| enke_graeber2023/A_beliefs | 20 | 13 | 17 | 22 |
| enke_graeber2023/A_beliefs | 25 | 15 | 20 | 26 |
| enke_graeber2023/A_beliefs | 30 | 17 | 23 | 30 |
| enke_graeber2023/A_beliefs | 40 | 21 | 28 | 38 |
| augenblick2025/1a | 10 | 12 | 14 | 18 |
| augenblick2025/1a | 15 | 15 | 19 | 25 |
| augenblick2025/1a | 20 | 17 | 23 | 31 |
| augenblick2025/1a | 25 | 20 | 27 | 37 |
| augenblick2025/1a | 30 | 23 | 32 | 44 |
| augenblick2025/1a | 40 | 29 | 40 | 56 |
| augenblick2025/1b | 10 | 13 | 16 | 21 |
| augenblick2025/1b | 15 | 17 | 22 | 28 |
| augenblick2025/1b | 20 | 21 | 27 | 36 |
| augenblick2025/1b | 25 | 25 | 33 | 44 |
| augenblick2025/1b | 30 | 28 | 38 | 51 |
| augenblick2025/1b | 40 | 36 | 49 | 66 |

Both studies in one session (2 × 30 scoring items, 2 × 2 checks, practice once), based on enke_graeber2023/A_beliefs: median person 29 min, 75th pct 41, 90th pct 56.

The anchor is enke_graeber2023/A_beliefs (median 23 s per item): like the pilot items, each trial states a base rate and one piece of evidence and asks for a probability. Augenblick's trials take longer (card or ball draws, more to read) and are an upper bound.
