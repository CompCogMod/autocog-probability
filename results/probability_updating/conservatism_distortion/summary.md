# A test that separates conservatism from distortion: design simulation

Answers Derek Powell's review of evid-reasoning PR 29 (7 December 2026): items selected with the analysis plan's own response model, with no lapse or shortcut component, and per-person recovery and trade-offs reported for each design. The strength-dependent update (the plan's M5/M6) was added on 8 December, after the design review found that the one-weight model (M4) does not hold at strong evidence. Script: `scripts/design_conservatism_distortion.py`; tests: `tests/test_conservatism_distortion.py`.

## What this shows

1. **The strength-dependent model fits better than one weight, in both studies.** With distortion in both, M6 beats M4 by 65 AIC in Study 1a (S ≤ 1.75), 75 over Study 1a's full range, and 226 in Study 1b (both with the prior weight). The median power on strength is β = 0.70 (1a, S ≤ 1.75), 0.79 (1a, full range) and 0.72 (1b); Augenblick et al. report 0.76 for Study 1a. So the median person over-infers from evidence weaker than about S = 1.34 in 1b (a source right 79 times in 100) and under-infers from stronger evidence, and distortion still pulls the report toward 50% on top of that (median λ 0.84 in 1b).
2. **M6 predicts the strong trials that M4 missed.** Fitted to Study 1a's trials with S ≤ 1.75 and asked about each person's stronger trials, at S = 3.00 M6 expects a mean report of 0.79 with 8.6% of answers at 97% or more; people give 0.82 and 7.8%. M4 expected 0.77 and 1.7%. Within Study 1b, M6 also removes M4's under-prediction of updates on weak evidence (table below).
3. **Study 1a's people are not described by normal spreads, so the designs are chosen and scored in Study 1b.** In both M6 fits to Study 1a the spread of λ goes to the upper bound of the search and the spread of β to the lower one (list below the fits): the model describes the average answer well but not how people differ. The Study 1a population is shown for comparison only. Study 1b's M6 population needs its noise scaled by 0.33 to match the observed split-half of k.
4. **For k, 97% items are not needed and a test of only 97% items is the worst. For λ and β, strong items help in the simulation, but that gain may come from the noise model rather than from people.** In the Study 1b M6 population, k's reliability is 0.63 for the earlier 97%-only test, 0.73 for the current pilot list, 0.78 for items capped at 80% chosen for k, and 0.78 when 97% items are allowed. Allowing strong items raises λ (0.66 → 0.78 for designs chosen for k and λ) and β (0.12 → 0.34 for designs chosen for k, β and λ), and the selection then mixes them with weak items (16 of 30 items at 95% or more, the rest mostly at 60–75%). But this population does not answer strong items as people do. On Study 1b's strongest trials (S = 1.75) it gives 17% of answers at 97% or more at the noise designs are scored with (6.3% at the fitted noise); people give 1.6%. On the 97% items of the design chosen for k, β and λ it gives 31%, and no data reach those items (table "Do the populations answer like people at the top of the scale?"). With constant Beta noise an answer near the top has little spread, so strong items look precise about λ and β; the simulation does not show that the test needs 95–97% items for them. The conclusion for k does not rest on this: the 97%-only test is already the worst for k, and it would only fall further if strong items carry less information than the model gives them.
5. **Each person's power on strength is barely measurable in 30 items.** β's best reliability is 0.34, from designs that mix weak and strong evidence; with items capped at 80% it is at most 0.12. Where strong items enter, k and β trade off in each person's posterior (correlation −0.30 for the design chosen for k, β and λ).
6. **The prior weight reaches a reliability of 0.51 in a test chosen for all four parameters**, and priors of 2–98% add little (0.53). Study 1b's priors are 25–50%, so the wide-prior figure rests on the model outside its data. People whose prior weight really is 1, scored with the stated prior taken as exact, give k a reliability 0.03 to 0.10 higher (a different simulated population, not a different score).
7. **The earlier least-squares β mixes k with distortion and, on strong items, with the power.** On the 97%-only test it correlates 0.68 with a simulated person's true k, 0.53 with λ and 0.37 with β; on the items capped at 80% chosen for k, 0.82, 0.34 and 0.06.
8. **The ranking of designs for k is much the same under M4.** In the Study 1b M4 population k's reliability is 0.64 for the 97%-only test, 0.77 for the pilot list and 0.79 for the items capped at 80% that were chosen for k under M6.

Limits: two datasets from one paper; constant Beta noise, which in the Study 1b populations puts too many answers at the top of the scale (point 4); a person's parameters assumed uncorrelated; four-parameter models fitted on a coarser grid; the earlier one-weight version of this file (with its review) is in the repository history.

## Model

Symbols as in the analysis plan (`docs/conservatism-v-distortion-analysis-plan.md` §3.1–3.2 in evid-reasoning), with a weight on the prior γ added:

- belief: logit π₁ = γ · logit(prior) + g(ℓ), where ℓ is the signed log likelihood ratio and S = |ℓ|;
- update: g(ℓ) = sign(ℓ) · k · S^β. With β = 1 this is the one-weight form, g = α · ℓ with α = k (M2, M4); with β free it is the strength-dependent form (M5, M6), where k is the weight on evidence of strength 1 and the weight on evidence of strength S is k · S^(β − 1);
- expected report: μ = λ · π₁ + (1 − λ) / 2;
- report: Beta(μφ, (1 − μ)φ), reports clipped to [0.5%, 99.5%]. Simulated reports are rounded to whole percent.

Every report is fitted: there is no lapse, no repeat-the-prior, evidence-only or 50% component. Each person has their own values of the parameters a model leaves free (log k, log γ, logit λ, log β), drawn from independent normals; φ is one value per dataset. In tables, k is reported in the column for the weight on evidence, so for M2 and M4 it is α.

Strength in this file is S = |log likelihood ratio|. One signal from a source right a times in 100 has S = ln(a / (100 − a)):

| source right | likelihood ratio | S |
|---|---|---|
| 55 in 100 | 1.22 | 0.20 |
| 60 in 100 | 1.50 | 0.41 |
| 65 in 100 | 1.86 | 0.62 |
| 70 in 100 | 2.33 | 0.85 |
| 75 in 100 | 3.00 | 1.10 |
| 80 in 100 | 4.00 | 1.39 |
| 85 in 100 | 5.67 | 1.73 |
| 90 in 100 | 9.00 | 2.20 |
| 95 in 100 | 19.00 | 2.94 |
| 97 in 100 | 32.33 | 3.48 |

## Which model the data support, with no lapse

Data: Augenblick, Lazarus & Thaler (2025) Study 1a (one-card questions, symmetric and asymmetric decks; prior always 50%; S up to 3.00) and Study 1b (priors 25%, 33%, 50%; S up to 1.75). These are the stated-prior datasets the project kept and has not stopped: Enke & Graeber and Hill were stopped on 7 December, and Buser, Dickinson and Powell use the person's own previous report as the prior, which under this model is itself distorted. Two datasets from one paper is a narrow base. Study 1a is fitted twice: to its full range, and to S ≤ 1.75 so that its stronger trials can be predicted out of sample. A weight on the prior is not fitted where every prior is 50%.

Per-person parameters marginalised on a grid (four-parameter models on a coarser grid); AIC counts the population parameters; ΔAIC within each dataset and range.

| dataset | range | model | people | trials | ΔAIC | φ | k median (SD log) | γ median (SD log) | λ median (SD logit) | β median (SD log) |
|---|---|---|---|---|---|---|---|---|---|---|
| Augenblick 1a | S ≤ 1.75 | strength-dependent + distortion (M6) | 552 | 5778 | 0 | 12.4 | 0.93 (0.20) |  | 0.80 (5.00) | 0.70 (0.03) |
| Augenblick 1a | S ≤ 1.75 | evidence weight + distortion (M4) | 552 | 5778 | 65 | 12.5 | 1.32 (0.71) |  | 0.61 (0.22) |  |
| Augenblick 1a | S ≤ 1.75 | strength-dependent (M5) | 552 | 5778 | 67 | 12.4 | 0.67 (0.45) |  |  | 0.68 (0.28) |
| Augenblick 1a | S ≤ 1.75 | distortion (M3) | 552 | 5778 | 125 | 11.9 |  |  | 0.39 (5.00) |  |
| Augenblick 1a | S ≤ 1.75 | evidence weight (M2) | 552 | 5778 | 220 | 11.9 | 0.67 (0.47) |  |  |  |
| Augenblick 1a | S ≤ 1.75 | Bayes (M1) | 552 | 5778 | 1155 | 10.0 |  |  |  |  |
| Augenblick 1a | full | strength-dependent + distortion (M6) | 552 | 6624 | 0 | 9.5 | 0.94 (0.03) |  | 0.98 (5.00) | 0.79 (0.03) |
| Augenblick 1a | full | evidence weight + distortion (M4) | 552 | 6624 | 75 | 9.4 | 0.90 (0.05) |  | 0.87 (5.00) |  |
| Augenblick 1a | full | distortion (M3) | 552 | 6624 | 113 | 9.4 |  |  | 0.77 (2.07) |  |
| Augenblick 1a | full | strength-dependent (M5) | 552 | 6624 | 175 | 9.5 | 0.67 (0.44) |  |  | 0.76 (0.19) |
| Augenblick 1a | full | evidence weight (M2) | 552 | 6624 | 301 | 9.3 | 0.60 (0.47) |  |  |  |
| Augenblick 1a | full | Bayes (M1) | 552 | 6624 | 2240 | 7.7 |  |  |  |  |
| Augenblick 1b | full | M6 + prior weight | 500 | 7500 | 0 | 14.6 | 1.09 (0.50) | 1.16 (0.29) | 0.84 (0.74) | 0.72 (0.26) |
| Augenblick 1b | full | evidence + prior weights + distortion | 500 | 7500 | 226 | 14.1 | 1.12 (0.62) | 1.24 (0.28) | 0.79 (0.65) |  |
| Augenblick 1b | full | strength-dependent + distortion (M6) | 500 | 7500 | 329 | 13.3 | 0.92 (0.51) |  | 0.94 (1.44) | 0.69 (0.25) |
| Augenblick 1b | full | evidence weight + distortion (M4) | 500 | 7500 | 596 | 12.8 | 0.89 (0.63) |  | 0.92 (1.29) |  |
| Augenblick 1b | full | evidence + prior weights | 500 | 7500 | 711 | 13.0 | 0.70 (0.45) | 0.82 (0.33) |  |  |
| Augenblick 1b | full | strength-dependent (M5) | 500 | 7500 | 941 | 12.2 | 0.79 (0.41) |  |  | 0.64 (0.32) |
| Augenblick 1b | full | evidence weight (M2) | 500 | 7500 | 1442 | 11.4 | 0.71 (0.45) |  |  |  |
| Augenblick 1b | full | distortion (M3) | 500 | 7500 | 1729 | 9.8 |  |  | 0.86 (1.09) |  |
| Augenblick 1b | full | Bayes (M1) | 500 | 7500 | 3161 | 9.1 |  |  |  |  |

Spreads at the bounds of the search (0.03 and 5.00), a sign that a normal spread does not describe the people in that parameter; such a fit can describe the average answer but not stand in as a population of individuals:

- Augenblick 1a, S ≤ 1.75, strength-dependent + distortion (M6): SD of λ 5.00, SD of β 0.03
- Augenblick 1a, S ≤ 1.75, distortion (M3): SD of λ 5.00
- Augenblick 1a, full, strength-dependent + distortion (M6): SD of k (α in M2/M4) 0.03, SD of λ 5.00, SD of β 0.03
- Augenblick 1a, full, evidence weight + distortion (M4): SD of λ 5.00

## Does the fit hold at strong evidence?

Reports by evidence strength, folded so the evidence points toward H. Predicted: each trial's expectation under its person's posterior at the fitted noise. For fits to S ≤ 1.75, the stronger trials are predicted from each person's weaker trials alone (out of sample: "in the fit" says no). No dataset here reaches the 97% items (S = 3.48).

| dataset | fit range | model | S | in the fit | trials | mean report: observed | predicted | reports of 97% or more: observed | predicted |
|---|---|---|---|---|---|---|---|---|---|
| Augenblick 1a | S ≤ 1.75 | evidence weight + distortion (M4) | 0.00–0.25 | yes | 1717 | 0.544 | 0.532 | 0.3% | 0.0% |
| Augenblick 1a | S ≤ 1.75 | evidence weight + distortion (M4) | 0.27–0.50 | yes | 2147 | 0.605 | 0.591 | 0.1% | 0.0% |
| Augenblick 1a | S ≤ 1.75 | evidence weight + distortion (M4) | 0.75–1.02 | yes | 1106 | 0.651 | 0.670 | 0.2% | 0.3% |
| Augenblick 1a | S ≤ 1.75 | evidence weight + distortion (M4) | 1.25–1.51 | yes | 537 | 0.719 | 0.709 | 0.2% | 0.7% |
| Augenblick 1a | S ≤ 1.75 | evidence weight + distortion (M4) | 1.75–1.75 | yes | 271 | 0.754 | 0.739 | 1.5% | 1.1% |
| Augenblick 1a | S ≤ 1.75 | evidence weight + distortion (M4) | 2.00–2.00 | no | 263 | 0.786 | 0.751 | 2.7% | 1.3% |
| Augenblick 1a | S ≤ 1.75 | evidence weight + distortion (M4) | 2.48–2.50 | no | 288 | 0.815 | 0.764 | 5.9% | 1.6% |
| Augenblick 1a | S ≤ 1.75 | evidence weight + distortion (M4) | 3.00–3.00 | no | 295 | 0.816 | 0.766 | 7.8% | 1.7% |
| Augenblick 1a | S ≤ 1.75 | strength-dependent + distortion (M6) | 0.00–0.25 | yes | 1717 | 0.544 | 0.542 | 0.3% | 0.0% |
| Augenblick 1a | S ≤ 1.75 | strength-dependent + distortion (M6) | 0.27–0.50 | yes | 2147 | 0.605 | 0.599 | 0.1% | 0.0% |
| Augenblick 1a | S ≤ 1.75 | strength-dependent + distortion (M6) | 0.75–1.02 | yes | 1106 | 0.651 | 0.669 | 0.2% | 0.2% |
| Augenblick 1a | S ≤ 1.75 | strength-dependent + distortion (M6) | 1.25–1.51 | yes | 537 | 0.719 | 0.710 | 0.2% | 0.7% |
| Augenblick 1a | S ≤ 1.75 | strength-dependent + distortion (M6) | 1.75–1.75 | yes | 271 | 0.754 | 0.747 | 1.5% | 2.0% |
| Augenblick 1a | S ≤ 1.75 | strength-dependent + distortion (M6) | 2.00–2.00 | no | 263 | 0.786 | 0.764 | 2.7% | 3.0% |
| Augenblick 1a | S ≤ 1.75 | strength-dependent + distortion (M6) | 2.48–2.50 | no | 288 | 0.815 | 0.787 | 5.9% | 5.8% |
| Augenblick 1a | S ≤ 1.75 | strength-dependent + distortion (M6) | 3.00–3.00 | no | 295 | 0.816 | 0.793 | 7.8% | 8.6% |
| Augenblick 1a | full | evidence weight + distortion (M4) | 0.00–0.25 | yes | 1717 | 0.544 | 0.523 | 0.3% | 0.0% |
| Augenblick 1a | full | evidence weight + distortion (M4) | 0.27–0.50 | yes | 2147 | 0.605 | 0.572 | 0.1% | 0.0% |
| Augenblick 1a | full | evidence weight + distortion (M4) | 0.75–1.02 | yes | 1106 | 0.651 | 0.661 | 0.2% | 0.3% |
| Augenblick 1a | full | evidence weight + distortion (M4) | 1.25–1.51 | yes | 537 | 0.719 | 0.718 | 0.2% | 1.5% |
| Augenblick 1a | full | evidence weight + distortion (M4) | 1.75–1.75 | yes | 271 | 0.754 | 0.766 | 1.5% | 4.4% |
| Augenblick 1a | full | evidence weight + distortion (M4) | 2.00–2.00 | yes | 263 | 0.786 | 0.792 | 2.7% | 7.9% |
| Augenblick 1a | full | evidence weight + distortion (M4) | 2.48–2.50 | yes | 288 | 0.815 | 0.825 | 5.9% | 16.7% |
| Augenblick 1a | full | evidence weight + distortion (M4) | 3.00–3.00 | yes | 295 | 0.816 | 0.839 | 7.8% | 24.8% |
| Augenblick 1a | full | strength-dependent + distortion (M6) | 0.00–0.25 | yes | 1717 | 0.544 | 0.536 | 0.3% | 0.0% |
| Augenblick 1a | full | strength-dependent + distortion (M6) | 0.27–0.50 | yes | 2147 | 0.605 | 0.592 | 0.1% | 0.0% |
| Augenblick 1a | full | strength-dependent + distortion (M6) | 0.75–1.02 | yes | 1106 | 0.651 | 0.672 | 0.2% | 0.3% |
| Augenblick 1a | full | strength-dependent + distortion (M6) | 1.25–1.51 | yes | 537 | 0.719 | 0.719 | 0.2% | 1.3% |
| Augenblick 1a | full | strength-dependent + distortion (M6) | 1.75–1.75 | yes | 271 | 0.754 | 0.759 | 1.5% | 3.3% |
| Augenblick 1a | full | strength-dependent + distortion (M6) | 2.00–2.00 | yes | 263 | 0.786 | 0.780 | 2.7% | 5.4% |
| Augenblick 1a | full | strength-dependent + distortion (M6) | 2.48–2.50 | yes | 288 | 0.815 | 0.809 | 5.9% | 10.8% |
| Augenblick 1a | full | strength-dependent + distortion (M6) | 3.00–3.00 | yes | 295 | 0.816 | 0.824 | 7.8% | 16.9% |
| Augenblick 1b | full | M6 + prior weight | 0.05–0.20 | yes | 2988 | 0.551 | 0.549 | 0.5% | 0.4% |
| Augenblick 1b | full | M6 + prior weight | 0.50–0.50 | yes | 1485 | 0.623 | 0.614 | 0.7% | 0.9% |
| Augenblick 1b | full | M6 + prior weight | 1.25–1.25 | yes | 1534 | 0.711 | 0.708 | 1.1% | 3.3% |
| Augenblick 1b | full | M6 + prior weight | 1.75–1.75 | yes | 1493 | 0.753 | 0.749 | 1.6% | 5.2% |
| Augenblick 1b | full | evidence + prior weights + distortion | 0.05–0.20 | yes | 2988 | 0.551 | 0.531 | 0.5% | 0.3% |
| Augenblick 1b | full | evidence + prior weights + distortion | 0.50–0.50 | yes | 1485 | 0.623 | 0.597 | 0.7% | 0.7% |
| Augenblick 1b | full | evidence + prior weights + distortion | 1.25–1.25 | yes | 1534 | 0.711 | 0.708 | 1.1% | 3.2% |
| Augenblick 1b | full | evidence + prior weights + distortion | 1.75–1.75 | yes | 1493 | 0.753 | 0.757 | 1.6% | 5.3% |
| Augenblick 1b | full | evidence weight + distortion (M4) | 0.05–0.20 | yes | 2988 | 0.551 | 0.528 | 0.5% | 0.2% |
| Augenblick 1b | full | evidence weight + distortion (M4) | 0.50–0.50 | yes | 1485 | 0.623 | 0.592 | 0.7% | 0.6% |
| Augenblick 1b | full | evidence weight + distortion (M4) | 1.25–1.25 | yes | 1534 | 0.711 | 0.704 | 1.1% | 3.8% |
| Augenblick 1b | full | evidence weight + distortion (M4) | 1.75–1.75 | yes | 1493 | 0.753 | 0.758 | 1.6% | 7.5% |
| Augenblick 1b | full | strength-dependent + distortion (M6) | 0.05–0.20 | yes | 2988 | 0.551 | 0.549 | 0.5% | 0.3% |
| Augenblick 1b | full | strength-dependent + distortion (M6) | 0.50–0.50 | yes | 1485 | 0.623 | 0.614 | 0.7% | 0.8% |
| Augenblick 1b | full | strength-dependent + distortion (M6) | 1.25–1.25 | yes | 1534 | 0.711 | 0.705 | 1.1% | 3.8% |
| Augenblick 1b | full | strength-dependent + distortion (M6) | 1.75–1.75 | yes | 1493 | 0.753 | 0.747 | 1.6% | 6.5% |

## Do the populations answer like people at the top of the scale?

Share of reports at 97% or more, by evidence strength (folded toward H), from new people drawn from each generating population on its dataset's trials, at the fitted noise and at the calibrated noise every design is scored with ("Is the fitted model as noisy as people are?", below). Unlike the table above, these are not predictions for the same people from their own answers. The last rows give the share on each design's items at 95% or more, which no dataset here reaches.

| population | data | S | trials | observed | population, fitted noise | population, scored noise |
|---|---|---|---|---|---|---|
| Study 1b, M6 + prior weight | Augenblick 1b | 0.05–0.20 | 2988 | 0.5% | 0.3% | 2.9% |
| Study 1b, M6 + prior weight | Augenblick 1b | 0.50–0.50 | 1485 | 0.7% | 1.1% | 5.7% |
| Study 1b, M6 + prior weight | Augenblick 1b | 1.25–1.25 | 1534 | 1.1% | 3.8% | 12.2% |
| Study 1b, M6 + prior weight | Augenblick 1b | 1.75–1.75 | 1493 | 1.6% | 6.3% | 16.9% |
| Study 1b, M4 + prior weight | Augenblick 1b | 0.05–0.20 | 2988 | 0.5% | 0.2% | 4.8% |
| Study 1b, M4 + prior weight | Augenblick 1b | 0.50–0.50 | 1485 | 0.7% | 0.9% | 8.5% |
| Study 1b, M4 + prior weight | Augenblick 1b | 1.25–1.25 | 1534 | 1.1% | 4.1% | 18.4% |
| Study 1b, M4 + prior weight | Augenblick 1b | 1.75–1.75 | 1493 | 1.6% | 6.9% | 24.6% |
| Study 1a, M6 (γ from 1b) | Augenblick 1a | 0.00–0.25 | 1717 | 0.3% | 0.0% | 0.0% |
| Study 1a, M6 (γ from 1b) | Augenblick 1a | 0.27–0.50 | 2147 | 0.1% | 0.0% | 0.0% |
| Study 1a, M6 (γ from 1b) | Augenblick 1a | 0.75–1.02 | 1106 | 0.2% | 0.1% | 0.4% |
| Study 1a, M6 (γ from 1b) | Augenblick 1a | 1.25–1.51 | 537 | 0.2% | 0.6% | 1.4% |
| Study 1a, M6 (γ from 1b) | Augenblick 1a | 1.75–1.75 | 271 | 1.5% | 1.4% | 2.7% |
| Study 1a, M6 (γ from 1b) | Augenblick 1a | 2.00–2.00 | 263 | 2.7% | 2.3% | 4.0% |
| Study 1a, M6 (γ from 1b) | Augenblick 1a | 2.48–2.50 | 288 | 5.9% | 4.7% | 6.9% |
| Study 1a, M6 (γ from 1b) | Augenblick 1a | 3.00–3.00 | 295 | 7.8% | 7.8% | 10.5% |
| Study 1b, M6 + prior weight | earlier robust test (97% only, priors 10–80%): items at 95% or more | 3.48–3.48 | 30 | | 14.3% | 28.1% |
| Study 1b, M6 + prior weight | current pilot list (75–97%, priors 20–80%): items at 95% or more | 3.48–3.48 | 12 | | 14.3% | 28.2% |
| Study 1b, M6 + prior weight | selected for k: ≤ 97%: items at 95% or more | 3.48–3.48 | 6 | | 14.9% | 27.5% |
| Study 1b, M6 + prior weight | selected for k and λ: ≤ 97%: items at 95% or more | 2.94–3.48 | 12 | | 23.0% | 38.8% |
| Study 1b, M6 + prior weight | selected for k, β and λ: ≤ 97%: items at 95% or more | 2.94–3.48 | 16 | | 17.6% | 30.8% |
| Study 1b, M6 + prior weight | selected for all four: ≤ 97%: items at 95% or more | 2.94–3.48 | 14 | | 17.0% | 29.5% |
| Study 1b, M6 + prior weight | selected for all four: ≤ 97%, priors 2–98%: items at 95% or more | 2.94–3.48 | 14 | | 18.3% | 30.0% |
| Study 1b, M4 + prior weight | earlier robust test (97% only, priors 10–80%): items at 95% or more | 3.48–3.48 | 30 | | 14.5% | 37.2% |
| Study 1b, M4 + prior weight | current pilot list (75–97%, priors 20–80%): items at 95% or more | 3.48–3.48 | 12 | | 14.5% | 37.3% |
| Study 1b, M4 + prior weight | selected for k: ≤ 97%: items at 95% or more | 3.48–3.48 | 6 | | 14.3% | 35.8% |
| Study 1b, M4 + prior weight | selected for k and λ: ≤ 97%: items at 95% or more | 2.94–3.48 | 12 | | 19.1% | 43.5% |
| Study 1b, M4 + prior weight | selected for k, β and λ: ≤ 97%: items at 95% or more | 2.94–3.48 | 16 | | 15.7% | 37.5% |
| Study 1b, M4 + prior weight | selected for all four: ≤ 97%: items at 95% or more | 2.94–3.48 | 14 | | 15.2% | 36.1% |
| Study 1b, M4 + prior weight | selected for all four: ≤ 97%, priors 2–98%: items at 95% or more | 2.94–3.48 | 14 | | 15.3% | 35.2% |
| Study 1a, M6 (γ from 1b) | earlier robust test (97% only, priors 10–80%): items at 95% or more | 3.48–3.48 | 30 | | 14.4% | 16.3% |
| Study 1a, M6 (γ from 1b) | current pilot list (75–97%, priors 20–80%): items at 95% or more | 3.48–3.48 | 12 | | 14.5% | 16.3% |
| Study 1a, M6 (γ from 1b) | selected for k: ≤ 97%: items at 95% or more | 3.48–3.48 | 6 | | 15.1% | 16.5% |
| Study 1a, M6 (γ from 1b) | selected for k and λ: ≤ 97%: items at 95% or more | 2.94–3.48 | 12 | | 29.3% | 30.7% |
| Study 1a, M6 (γ from 1b) | selected for k, β and λ: ≤ 97%: items at 95% or more | 2.94–3.48 | 16 | | 20.5% | 21.7% |
| Study 1a, M6 (γ from 1b) | selected for all four: ≤ 97%: items at 95% or more | 2.94–3.48 | 14 | | 20.1% | 21.1% |
| Study 1a, M6 (γ from 1b) | selected for all four: ≤ 97%, priors 2–98%: items at 95% or more | 2.94–3.48 | 14 | | 21.9% | 22.8% |

## Generating populations

Designs are selected for, and scored first in, **Study 1b, M6 + prior weight**. The other two are shown for comparison: the same study under the one-weight model, and Study 1a, whose fitted spreads hit the bounds of the search (above), so its reliabilities say little about individual differences.

| population | dataset | fit range | k median (SD log) | γ median (SD log) | λ median (SD logit) | β median (SD log) | φ | noise scale |
|---|---|---|---|---|---|---|---|---|
| Study 1b, M6 + prior weight | Augenblick 1b | full | 1.09 (0.50) | 1.16 (0.29) | 0.84 (0.74) | 0.72 (0.26) | 14.6 | × 0.33 |
| Study 1b, M4 + prior weight | Augenblick 1b | full | 1.12 (0.62) | 1.24 (0.28) | 0.79 (0.65) |  | 14.1 | × 0.22 |
| Study 1a, M6 (γ from 1b) | Augenblick 1a | S ≤ 1.75 | 0.93 (0.20) | 1.16 (0.29), from Augenblick 1b | 0.80 (5.00) | 0.70 (0.03) | 12.4 | × 0.73 |

Correlations between a person's parameters are assumed 0. In the M4 population β is 1 for everyone.

## Is the fitted model as noisy as people are?

Split-half reliability of each person's k (posterior mean, Spearman–Brown, median of 10 random splits) in the real data and in people simulated from the population on the same trials, with φ scaled down. The noise scale above is where the two match (1 if the fit is already noisier than people). Every design is scored at that noise.

| population | trials per person | data | φ × | split-half k (10th–90th percentile) |
|---|---|---|---|---|
| Study 1b, M6 + prior weight | 15 | observed |  | 0.65 (0.62–0.67) |
| Study 1b, M6 + prior weight | 15 | simulated from the fit | 1.00 | 0.78 (0.76–0.80) |
| Study 1b, M6 + prior weight | 15 | simulated from the fit | 0.70 | 0.72 (0.69–0.75) |
| Study 1b, M6 + prior weight | 15 | simulated from the fit | 0.50 | 0.73 (0.73–0.75) |
| Study 1b, M6 + prior weight | 15 | simulated from the fit | 0.35 | 0.65 (0.63–0.69) |
| Study 1b, M6 + prior weight | 15 | simulated from the fit | 0.25 | 0.60 (0.58–0.62) |
| Study 1b, M6 + prior weight | 15 | simulated from the fit | 0.18 | 0.58 (0.56–0.60) |
| Study 1b, M4 + prior weight | 15 | observed |  | 0.63 (0.61–0.65) |
| Study 1b, M4 + prior weight | 15 | simulated from the fit | 1.00 | 0.81 (0.80–0.83) |
| Study 1b, M4 + prior weight | 15 | simulated from the fit | 0.70 | 0.77 (0.76–0.78) |
| Study 1b, M4 + prior weight | 15 | simulated from the fit | 0.50 | 0.74 (0.73–0.76) |
| Study 1b, M4 + prior weight | 15 | simulated from the fit | 0.35 | 0.72 (0.68–0.74) |
| Study 1b, M4 + prior weight | 15 | simulated from the fit | 0.25 | 0.66 (0.63–0.67) |
| Study 1b, M4 + prior weight | 15 | simulated from the fit | 0.18 | 0.58 (0.57–0.61) |
| Study 1a, M6 (γ from 1b) | 10 | observed |  | 0.57 (0.55–0.60) |
| Study 1a, M6 (γ from 1b) | 10 | simulated from the fit | 1.00 | 0.68 (0.66–0.70) |
| Study 1a, M6 (γ from 1b) | 10 | simulated from the fit | 0.70 | 0.55 (0.53–0.58) |
| Study 1a, M6 (γ from 1b) | 10 | simulated from the fit | 0.50 | 0.49 (0.49–0.50) |
| Study 1a, M6 (γ from 1b) | 10 | simulated from the fit | 0.35 | 0.48 (0.44–0.50) |
| Study 1a, M6 (γ from 1b) | 10 | simulated from the fit | 0.25 | 0.28 (0.26–0.33) |
| Study 1a, M6 (γ from 1b) | 10 | simulated from the fit | 0.18 | 0.39 (0.32–0.42) |

## Designs

Selected designs were built from a candidate grid one item at a time (each item at most twice), choosing the item that most raises the mean Fisher-information reliability of the named parameters in Study 1b, M6 + prior weight. Every design was then scored by simulating 1,000 people per population and computing each person's grid posterior.

| design | priors | at 50% | uninformative | median S | max S |
|---|---|---|---|---|---|
| earlier robust test (97% only, priors 10–80%) | 10%–80% | 4 | 0 | 3.48 | 3.48 |
| current pilot list (75–97%, priors 20–80%) | 20%–80% | 0 | 0 | 2.2 | 3.48 |
| balanced: priors 10/30/50/70/90 × 60/70/80% × for/against | 10%–90% | 6 | 0 | 0.85 | 1.39 |
| selected for k: ≤ 80% | 10%–90% | 11 | 0 | 1.39 | 1.39 |
| selected for k: ≤ 97% | 10%–90% | 12 | 0 | 1.39 | 3.48 |
| selected for k and λ: ≤ 80% | 10%–90% | 8 | 0 | 1.39 | 1.39 |
| selected for k and λ: ≤ 97% | 10%–90% | 7 | 0 | 2.2 | 3.48 |
| selected for k, β and λ: ≤ 80% | 10%–90% | 7 | 0 | 1.24 | 1.39 |
| selected for k, β and λ: ≤ 97% | 10%–90% | 4 | 0 | 2.94 | 3.48 |
| selected for all four: ≤ 97% | 10%–90% | 0 | 0 | 1.24 | 3.48 |
| selected for all four: ≤ 97%, priors 2–98% | 2%–98% | 0 | 0 | 1.24 | 3.48 |

### Reliability of each person's parameters (30 trials, Study 1b, M6 + prior weight)

Reliability = 1 − mean posterior variance / population variance, at the calibrated noise. "k, γ fixed" scores people whose prior weight really is 1 with the stated prior taken as exact (a different simulated population, not a different score). "n for r = .5" is the number of people needed to detect a true correlation of 0.5 between k in two blocks of this design (two-sided 5%, power 0.8), with the observed correlation attenuated by k's reliability.

| design | k | β | λ | γ | k, γ fixed | n for r = .5 (k) |
|---|---|---|---|---|---|---|
| earlier robust test (97% only, priors 10–80%) | 0.63 | 0.14 | 0.68 | 0.21 | 0.66 | 77 |
| current pilot list (75–97%, priors 20–80%) | 0.73 | 0.19 | 0.60 | 0.30 | 0.79 | 57 |
| balanced: priors 10/30/50/70/90 × 60/70/80% × for/against | 0.68 | 0.10 | 0.55 | 0.45 | 0.77 | 66 |
| selected for k: ≤ 80% | 0.78 | 0.03 | 0.40 | 0.36 | 0.82 | 50 |
| selected for k: ≤ 97% | 0.78 | 0.21 | 0.49 | 0.34 | 0.82 | 49 |
| selected for k and λ: ≤ 80% | 0.74 | 0.01 | 0.66 | 0.24 | 0.77 | 56 |
| selected for k and λ: ≤ 97% | 0.74 | 0.15 | 0.78 | 0.28 | 0.77 | 56 |
| selected for k, β and λ: ≤ 80% | 0.71 | 0.12 | 0.63 | 0.19 | 0.75 | 60 |
| selected for k, β and λ: ≤ 97% | 0.73 | 0.34 | 0.72 | 0.31 | 0.81 | 57 |
| selected for all four: ≤ 97% | 0.71 | 0.32 | 0.71 | 0.51 | 0.81 | 60 |
| selected for all four: ≤ 97%, priors 2–98% | 0.72 | 0.34 | 0.78 | 0.53 | 0.81 | 58 |

### The same designs in the comparison populations

| design | Study 1b, M4 + prior weight: k | λ | β | Study 1a, M6 (γ from 1b): k | λ | β |
|---|---|---|---|---|---|---|
| earlier robust test (97% only, priors 10–80%) | 0.64 | 0.73 |  | 0.37 | 0.85 | 0.03 |
| current pilot list (75–97%, priors 20–80%) | 0.77 | 0.65 |  | 0.37 | 0.81 | 0.03 |
| balanced: priors 10/30/50/70/90 × 60/70/80% × for/against | 0.69 | 0.54 |  | 0.27 | 0.80 | 0.01 |
| selected for k: ≤ 80% | 0.79 | 0.37 |  | 0.36 | 0.76 | −0.00 |
| selected for k: ≤ 97% | 0.81 | 0.50 |  | 0.39 | 0.82 | 0.02 |
| selected for k and λ: ≤ 80% | 0.74 | 0.64 |  | 0.32 | 0.84 | −0.00 |
| selected for k and λ: ≤ 97% | 0.76 | 0.76 |  | 0.34 | 0.93 | 0.01 |
| selected for k, β and λ: ≤ 80% | 0.71 | 0.61 |  | 0.30 | 0.82 | 0.01 |
| selected for k, β and λ: ≤ 97% | 0.79 | 0.71 |  | 0.32 | 0.92 | 0.05 |
| selected for all four: ≤ 97% | 0.78 | 0.70 |  | 0.33 | 0.92 | 0.05 |
| selected for all four: ≤ 97%, priors 2–98% | 0.79 | 0.74 |  | 0.35 | 0.97 | 0.07 |

### How strongly the estimates trade off, and what the earlier score measured (Study 1b, M6 + prior weight)

Posterior correlation: the mean, across people, of the correlation between two parameters in one person's posterior (0 means the design separates them). Least-squares β is the earlier score (regression of report log-odds on prior log-odds and ℓ, no intercept); the last three columns are its rank correlations, across simulated people, with their true k, β and λ.

| design | posterior corr k–λ | k–β | β–λ | k–γ | least-squares β with true k | with true β | with true λ |
|---|---|---|---|---|---|---|---|
| earlier robust test (97% only, priors 10–80%) | −0.39 | −0.53 | −0.12 | 0.36 | 0.68 | 0.37 | 0.53 |
| current pilot list (75–97%, priors 20–80%) | −0.43 | −0.41 | −0.13 | 0.48 | 0.72 | 0.22 | 0.53 |
| balanced: priors 10/30/50/70/90 × 60/70/80% × for/against | −0.39 | −0.01 | −0.01 | 0.49 | 0.76 | 0.04 | 0.33 |
| selected for k: ≤ 80% | −0.44 | −0.15 | −0.02 | 0.48 | 0.82 | 0.06 | 0.34 |
| selected for k: ≤ 97% | −0.43 | −0.27 | −0.08 | 0.45 | 0.74 | 0.18 | 0.40 |
| selected for k and λ: ≤ 80% | −0.45 | −0.17 | −0.01 | 0.41 | 0.82 | 0.07 | 0.38 |
| selected for k and λ: ≤ 97% | −0.36 | −0.34 | −0.09 | 0.41 | 0.75 | 0.21 | 0.36 |
| selected for k, β and λ: ≤ 80% | −0.41 | −0.05 | −0.02 | 0.40 | 0.80 | 0.11 | 0.35 |
| selected for k, β and λ: ≤ 97% | −0.31 | −0.30 | −0.09 | 0.56 | 0.73 | 0.30 | 0.42 |
| selected for all four: ≤ 97% | −0.32 | −0.35 | −0.09 | 0.56 | 0.70 | 0.31 | 0.44 |
| selected for all four: ≤ 97%, priors 2–98% | −0.24 | −0.36 | −0.05 | 0.53 | 0.67 | 0.22 | 0.33 |

### The selected items

- **selected for k: ≤ 80%** (prior/source accuracy × trials, for and against pooled): 10%/80%×3, 20%/80%×1, 30%/80%×2, 40%/75%×2, 40%/80%×4, 50%/70%×3, 50%/75%×4, 50%/80%×4, 60%/75%×2, 60%/80%×2, 70%/80%×2, 90%/80%×1
- **selected for k: ≤ 97%** (prior/source accuracy × trials, for and against pooled): 10%/75%×1, 10%/97%×3, 30%/90%×1, 30%/97%×1, 40%/75%×2, 40%/80%×2, 40%/85%×1, 40%/90%×1, 40%/97%×2, 50%/70%×4, 50%/75%×4, 50%/80%×4, 60%/80%×2, 70%/85%×1, 90%/85%×1
- **selected for k and λ: ≤ 80%** (prior/source accuracy × trials, for and against pooled): 10%/70%×2, 10%/75%×2, 10%/80%×3, 30%/80%×2, 40%/80%×3, 50%/75%×4, 50%/80%×4, 60%/80%×2, 70%/80%×2, 90%/70%×2, 90%/75%×2, 90%/80%×2
- **selected for k and λ: ≤ 97%** (prior/source accuracy × trials, for and against pooled): 10%/80%×1, 10%/90%×3, 10%/95%×2, 10%/97%×2, 20%/97%×2, 30%/90%×1, 30%/97%×1, 40%/80%×1, 40%/85%×1, 40%/90%×2, 40%/97%×1, 50%/75%×4, 50%/80%×3, 90%/90%×2, 90%/95%×2, 90%/97%×2
- **selected for k, β and λ: ≤ 80%** (prior/source accuracy × trials, for and against pooled): 10%/70%×2, 10%/75%×2, 10%/80%×2, 30%/60%×1, 30%/80%×2, 40%/60%×2, 40%/80%×2, 50%/60%×4, 50%/80%×3, 60%/60%×2, 60%/80%×2, 70%/80%×2, 90%/75%×2, 90%/80%×2
- **selected for k, β and λ: ≤ 97%** (prior/source accuracy × trials, for and against pooled): 10%/90%×1, 10%/95%×2, 10%/97%×4, 20%/75%×1, 20%/97%×1, 30%/60%×1, 30%/65%×1, 30%/97%×1, 40%/65%×2, 40%/70%×2, 40%/97%×2, 50%/65%×4, 60%/65%×2, 60%/97%×1, 90%/95%×2, 90%/97%×3
- **selected for all four: ≤ 97%** (prior/source accuracy × trials, for and against pooled): 10%/65%×2, 10%/75%×2, 10%/80%×1, 10%/95%×2, 10%/97%×4, 20%/60%×1, 20%/65%×1, 30%/60%×1, 30%/65%×2, 30%/97%×1, 40%/65%×2, 40%/70%×1, 60%/65%×2, 60%/97%×1, 70%/97%×1, 90%/65%×1, 90%/95%×1, 90%/97%×4
- **selected for all four: ≤ 97%, priors 2–98%** (prior/source accuracy × trials, for and against pooled): 2%/95%×2, 2%/97%×3, 10%/60%×1, 10%/65%×2, 10%/75%×1, 20%/65%×2, 20%/70%×1, 20%/97%×1, 30%/97%×1, 40%/65%×2, 40%/70%×2, 60%/65%×2, 60%/70%×2, 60%/97%×1, 80%/97%×1, 95%/97%×1, 98%/80%×1, 98%/95%×1, 98%/97%×3
