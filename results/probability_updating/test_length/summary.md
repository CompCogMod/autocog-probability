# How many items, and how long?

Reliability of each person's β by test length, and time per item from studies that recorded response times. Produced by `main_probability_test_length.py`. Tappin et al. (2020) is left out (memory confound).

## Reliability by number of scoring items

Predicted under each of the 13 study populations (fitted `llo_strategy_mix`, calibrated to each study's observed split-half reliability, as in `main_probability_beta_test.py`). Each mix keeps its proportions as it is shortened or lengthened. *Observed* is the existing studies' split-half reliability of β on their own items, projected by Spearman-Brown (median of 12 studies). The worst study is xie_hayes2022/expt2 for both mixes.

| items | pilot mix: median | pilot mix: worst | 97% only: median | 97% only: worst | observed: median |
|---|---|---|---|---|---|
| 10 | 0.76 | 0.36 | 0.82 | 0.49 | 0.57 |
| 12 | 0.79 | 0.40 | 0.85 | 0.53 | 0.62 |
| 15 | 0.82 | 0.45 | 0.87 | 0.59 | 0.67 |
| 18 | 0.85 | 0.50 | 0.89 | 0.63 | 0.71 |
| 20 | 0.86 | 0.52 | 0.90 | 0.66 | 0.73 |
| 25 | 0.89 | 0.58 | 0.92 | 0.70 | 0.77 |
| 30 | 0.90 | 0.62 | 0.93 | 0.74 | 0.80 |
| 35 | 0.92 | 0.66 | 0.94 | 0.77 | 0.82 |
| 40 | 0.93 | 0.69 | 0.95 | 0.79 | 0.84 |

Fewest items to reach a target:

| target | pilot mix | 97% only | observed (existing items) |
|---|---|---|---|
| median study ≥ 0.80 | 13 | 10 | 31 |
| median study ≥ 0.85 | 19 | 13 | >40 |
| median study ≥ 0.90 | 30 | 20 | >40 |
| worst study ≥ 0.70 | >40 | 25 | >40 |

Per-study values: `reliability_by_length.csv`, `observed_by_length.csv`. Figure: `reliability_by_length.png`.

## Time per item

Per-person mean seconds per item (trials capped at 300 s). *Whole page* timers include reading the problem; *response only* timers start after the problem is shown, so they are a floor.

| study | timer | people | trials each | median person (s) | 75th pct (s) | 90th pct (s) | first 3 trials (s) | later trials (s) |
|---|---|---|---|---|---|---|---|---|
| enke_graeber2023/A_beliefs | whole page | 500 | 12 | 23 | 34 | 49 | 23 | 17 |
| augenblick2025/1a | whole page | 552 | 19 | 35 | 52 | 76 | 38 | 25 |
| augenblick2025/1b | whole page | 500 | 15 | 45 | 64 | 91 | 49 | 34 |
| hill2017/exp1 | response only | 990 | 12 | 7 | 8 | 11 | 8 | 5 |
| dickinson2025/study2 | response only | 503 | 16 | 9 | 11 | 14 | 7 | 7 |
| xie_hayes2022/expt2 | response only | 205 | 9 | 5 | 7 | 12 | 6 | 3 |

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
