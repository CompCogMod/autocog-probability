# Is conservatism stable across contexts?

Per person, one Huber regression of reported log-odds on prior log-odds (α shared across contexts where priors vary) and log LR × context: β_c. *r*: rank correlation across people of β in two contexts, converted to Pearson's, with α̂ partialled out. *Reliability*: odd vs even trials of the context in the same regression, Spearman-Brown corrected. *Disattenuated*: r / √(rel₁ rel₂), the correlation of true weights (noisy when reliabilities are low; values above 1 are sampling error). *Δβ*: median paired difference (context 2 − context 1). Repeat-the-prior rates get the same treatment.

## Summary by kind of pair

Fisher-z averages weighted by people.

| study | pair kind | pairs | people | r | disattenuated | r, repeat rate | disattenuated, repeat |
|---|---|---|---|---|---|---|---|
| hill2017/exp1 | political | 9 | 112 | 0.29 | 0.90 | 0.39 | 0.59 |
| hill2017/exp1 | ego vs political | 6 | 326 | 0.29 | 0.82 | 0.41 | 0.57 |
| hill2017/exp2 | abstract vs political | 3 | 106 | 0.26 | 0.81 | 0.36 | 0.57 |
| dickinson2025 | neutral practice vs political | 4 | 503 | 0.20 | 0.40 | 0.30 | 0.40 |
| dickinson2025 | political | 6 | 503 | 0.32 | 0.63 | 0.41 | 0.52 |
| buser2018/main | ego task | 3 | 297 | 0.37 | 0.77 | 0.44 | 0.61 |
| augenblick2025/1a | format | 6 | 550 | 0.23 | 0.42 | 0.24 | 0.40 |
| augenblick2025/1b | format | 3 | 500 | 0.34 | 0.91 | 0.30 | 0.48 |
| augenblick2025/2 | session half | 1 | 490 | 0.15 | – | 0.20 | 0.99 |
| enke_graeber2023/A_beliefs | number format | 1 | 235 | 0.21 | 0.43 | 0.45 | 0.64 |
| xie_hayes2022/expt3 | informant format | 1 | 200 | 0.71 | 0.99 | 0.77 | – |

## Same kind vs different kind, matched trial counts

Averaged r (Fisher z, weighted by people) for pairs of the same kind (e.g. two political facts) and of different kinds (e.g. own IQ vs a political fact). Gap = same − different; 95% interval from a bootstrap over people. A gap near 0 means a change of domain costs no more consistency than a change of item.

| study | r, same kind | r, different kind | gap | 95% interval |
|---|---|---|---|---|
| hill2017/exp1 | 0.29 | 0.29 | -0.00 | -0.07 to +0.08 |
| dickinson2025 | 0.32 | 0.20 | +0.12 | +0.04 to +0.19 |

## Contexts

| study | context | kind | people | trials/person | median β | reliability | repeat rate | repeat reliability |
|---|---|---|---|---|---|---|---|---|
| hill2017/exp1 | abortion | political | 307 | 4 | 0.31 | 0.24 | 0.51 | 0.65 |
| hill2017/exp1 | bush_unemploy | political | 345 | 4 | 0.36 | 0.51 | 0.57 | 0.76 |
| hill2017/exp1 | kerry_share | political | 344 | 4 | 0.22 | 0.31 | 0.57 | 0.66 |
| hill2017/exp1 | obama_income | political | 327 | 4 | 0.39 | 0.33 | 0.50 | 0.72 |
| hill2017/exp1 | own IQ | ego | 979 | 4 | 0.24 | 0.41 | 0.58 | 0.73 |
| hill2017/exp1 | reagan_debt | political | 308 | 4 | 0.41 | 0.39 | 0.54 | 0.74 |
| hill2017/exp1 | romney_share | political | 324 | 4 | 0.14 | 0.29 | 0.55 | 0.64 |
| hill2017/exp2 | Doha day length | abstract | 389 | 4 | 0.56 | 0.34 | 0.48 | 0.64 |
| hill2017/exp2 | obama_income | political | 191 | 4 | 0.42 | 0.44 | 0.48 | 0.74 |
| hill2017/exp2 | reagan_debt | political | 92 | 4 | 0.63 | 0.08 | 0.46 | 0.73 |
| hill2017/exp2 | reagan_debt_cut50 | political | 106 | 4 | 0.40 | 0.59 | 0.49 | 0.71 |
| dickinson2025 | Mars (practice) | neutral practice | 503 | 4 | 0.68 | 0.48 | 0.26 | 0.72 |
| dickinson2025 | statement1 | political | 503 | 4 | 0.33 | 0.53 | 0.35 | 0.80 |
| dickinson2025 | statement2 | political | 503 | 4 | 0.34 | 0.47 | 0.32 | 0.76 |
| dickinson2025 | statement3 | political | 503 | 4 | 0.10 | 0.54 | 0.56 | 0.91 |
| dickinson2025 | statement4 | political | 503 | 4 | 0.38 | 0.60 | 0.28 | 0.78 |
| buser2018/main | anagrams | ego task | 297 | 6 | 0.29 | 0.44 | 0.27 | 0.73 |
| buser2018/main | matrices | ego task | 297 | 6 | 0.31 | 0.46 | 0.25 | 0.66 |
| buser2018/main | raven | ego task | 297 | 6 | 0.27 | 0.56 | 0.25 | 0.77 |
| augenblick2025/1a | single_asymmetric | format | 549 | 4 | 1.00 | 0.40 | 0.04 | 0.60 |
| augenblick2025/1a | single_symmetric | format | 552 | 7 | 0.95 | 0.54 | 0.05 | 0.53 |
| augenblick2025/1a | three_cards | format | 552 | 4 | 0.33 | 0.58 | 0.15 | 0.64 |
| augenblick2025/1a | uncertain_composition | format | 552 | 2 | 0.63 | 0.71 | 0.25 | 0.80 |
| augenblick2025/1b | 2_decks | format | 500 | 4 | 0.97 | 0.54 | 0.03 | 0.74 |
| augenblick2025/1b | 3_decks | format | 500 | 4 | 0.92 | 0.36 | 0.01 | 0.75 |
| augenblick2025/1b | 4_decks | format | 500 | 4 | 0.93 | 0.34 | 0.04 | 0.46 |
| augenblick2025/2 | first half | session half | 490 | 3 | 0.75 | -0.20 | 0.10 | 0.08 |
| augenblick2025/2 | second half | session half | 500 | 8 | 0.64 | 0.20 | 0.05 | 0.03 |
| enke_graeber2023/A_beliefs | baseline | number format | 500 | 12 | 0.38 | 0.54 | 0.23 | 0.72 |
| enke_graeber2023/A_beliefs | complex_numbers | number format | 235 | 6 | 0.12 | 0.46 | 0.21 | 0.68 |
| xie_hayes2022/expt3 | independent | informant format | 200 | 6 | 0.52 | 0.66 | 0.07 | – |
| xie_hayes2022/expt3 | sequential | informant format | 200 | 6 | 0.38 | 0.60 | 0.07 | – |

## Pairs

| study | context 1 | context 2 | people | r | rel 1 | rel 2 | disattenuated | Δβ | r, repeat |
|---|---|---|---|---|---|---|---|---|---|
| hill2017/exp1 | abortion | bush_unemploy | 120 | 0.28 | 0.24 | 0.51 | 0.81 | +0.00 | 0.19 |
| hill2017/exp1 | abortion | own IQ | 307 | 0.25 | 0.24 | 0.41 | 0.81 | -0.00 | 0.42 |
| hill2017/exp1 | abortion | reagan_debt | 95 | 0.30 | 0.24 | 0.39 | 0.97 | -0.00 | 0.54 |
| hill2017/exp1 | abortion | romney_share | 92 | 0.44 | 0.24 | 0.29 | 1.65 | -0.00 | 0.50 |
| hill2017/exp1 | bush_unemploy | kerry_share | 115 | 0.30 | 0.51 | 0.31 | 0.77 | +0.00 | 0.27 |
| hill2017/exp1 | bush_unemploy | obama_income | 109 | 0.21 | 0.51 | 0.33 | 0.51 | +0.00 | 0.48 |
| hill2017/exp1 | bush_unemploy | own IQ | 345 | 0.29 | 0.51 | 0.41 | 0.64 | -0.00 | 0.37 |
| hill2017/exp1 | kerry_share | own IQ | 344 | 0.33 | 0.31 | 0.41 | 0.92 | -0.00 | 0.34 |
| hill2017/exp1 | kerry_share | reagan_debt | 112 | 0.19 | 0.31 | 0.39 | 0.56 | +0.00 | 0.34 |
| hill2017/exp1 | kerry_share | romney_share | 116 | 0.29 | 0.31 | 0.29 | 0.95 | +0.00 | 0.35 |
| hill2017/exp1 | obama_income | own IQ | 327 | 0.34 | 0.33 | 0.41 | 0.92 | -0.00 | 0.48 |
| hill2017/exp1 | obama_income | reagan_debt | 101 | 0.33 | 0.33 | 0.39 | 0.93 | -0.00 | 0.35 |
| hill2017/exp1 | obama_income | romney_share | 116 | 0.30 | 0.33 | 0.29 | 0.95 | -0.00 | 0.52 |
| hill2017/exp1 | own IQ | reagan_debt | 308 | 0.29 | 0.41 | 0.39 | 0.74 | +0.00 | 0.43 |
| hill2017/exp1 | own IQ | romney_share | 324 | 0.26 | 0.41 | 0.29 | 0.75 | +0.00 | 0.40 |
| hill2017/exp2 | Doha day length | obama_income | 191 | 0.18 | 0.34 | 0.44 | 0.45 | -0.00 | 0.34 |
| hill2017/exp2 | Doha day length | reagan_debt | 92 | 0.33 | 0.34 | 0.08 | 1.96 | +0.00 | 0.17 |
| hill2017/exp2 | Doha day length | reagan_debt_cut50 | 106 | 0.33 | 0.34 | 0.59 | 0.74 | -0.00 | 0.55 |
| dickinson2025 | Mars (practice) | statement1 | 503 | 0.18 | 0.48 | 0.53 | 0.36 | -0.15 | 0.35 |
| dickinson2025 | Mars (practice) | statement2 | 503 | 0.26 | 0.48 | 0.47 | 0.54 | -0.18 | 0.30 |
| dickinson2025 | Mars (practice) | statement3 | 503 | 0.06 | 0.48 | 0.54 | 0.12 | -0.27 | 0.26 |
| dickinson2025 | Mars (practice) | statement4 | 503 | 0.30 | 0.48 | 0.60 | 0.55 | -0.13 | 0.31 |
| dickinson2025 | statement1 | statement2 | 503 | 0.45 | 0.53 | 0.47 | 0.91 | +0.00 | 0.49 |
| dickinson2025 | statement1 | statement3 | 503 | 0.24 | 0.53 | 0.54 | 0.44 | -0.03 | 0.35 |
| dickinson2025 | statement1 | statement4 | 503 | 0.31 | 0.53 | 0.60 | 0.55 | +0.00 | 0.41 |
| dickinson2025 | statement2 | statement3 | 503 | 0.26 | 0.47 | 0.54 | 0.51 | -0.04 | 0.42 |
| dickinson2025 | statement2 | statement4 | 503 | 0.33 | 0.47 | 0.60 | 0.62 | +0.00 | 0.40 |
| dickinson2025 | statement3 | statement4 | 503 | 0.31 | 0.54 | 0.60 | 0.54 | +0.08 | 0.41 |
| buser2018/main | anagrams | matrices | 297 | 0.37 | 0.44 | 0.46 | 0.83 | -0.00 | 0.43 |
| buser2018/main | anagrams | raven | 297 | 0.37 | 0.44 | 0.56 | 0.74 | -0.00 | 0.41 |
| buser2018/main | matrices | raven | 297 | 0.37 | 0.46 | 0.56 | 0.74 | -0.00 | 0.47 |
| augenblick2025/1a | single_asymmetric | single_symmetric | 549 | 0.32 | 0.40 | 0.54 | 0.69 | -0.05 | 0.38 |
| augenblick2025/1a | single_asymmetric | three_cards | 549 | 0.10 | 0.40 | 0.58 | 0.20 | -0.61 | 0.21 |
| augenblick2025/1a | single_asymmetric | uncertain_composition | 549 | 0.15 | 0.40 | 0.71 | 0.29 | -0.22 | 0.08 |
| augenblick2025/1a | single_symmetric | three_cards | 552 | 0.25 | 0.54 | 0.58 | 0.44 | -0.57 | 0.34 |
| augenblick2025/1a | single_symmetric | uncertain_composition | 552 | 0.27 | 0.54 | 0.71 | 0.43 | -0.07 | 0.12 |
| augenblick2025/1a | three_cards | uncertain_composition | 552 | 0.26 | 0.58 | 0.71 | 0.41 | +0.32 | 0.29 |
| augenblick2025/1b | 2_decks | 3_decks | 500 | 0.35 | 0.54 | 0.36 | 0.79 | -0.01 | 0.26 |
| augenblick2025/1b | 2_decks | 4_decks | 500 | 0.29 | 0.54 | 0.34 | 0.67 | -0.00 | 0.27 |
| augenblick2025/1b | 3_decks | 4_decks | 500 | 0.39 | 0.36 | 0.34 | 1.11 | +0.01 | 0.36 |
| augenblick2025/2 | first half | second half | 490 | 0.15 | -0.20 | 0.20 | – | -0.11 | 0.20 |
| enke_graeber2023/A_beliefs | baseline | complex_numbers | 235 | 0.21 | 0.54 | 0.46 | 0.43 | -0.04 | 0.45 |
| xie_hayes2022/expt3 | independent | sequential | 200 | 0.71 | 0.66 | 0.60 | 1.12 | -0.08 | 0.77 |
