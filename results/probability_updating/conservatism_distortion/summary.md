# A test that separates conservatism from distortion: design simulation

Answers Derek Powell's review of evid-reasoning PR 29 (7 December 2026): items selected with a generating model that has a weight on evidence (α), a weight on the prior (γ) and a distortion of the report (λ), with no lapse or shortcut component, and per-person recovery and trade-offs reported for each design. Script: `scripts/design_conservatism_distortion.py`; tests: `tests/test_conservatism_distortion.py`.

## What this shows

1. **Without a lapse, most of the measured conservatism in these two studies moves into distortion.** With a weight on evidence alone (M2), the median person's α is 0.67 in Study 1a and 0.71 in Study 1b. The best model in each adds distortion (and, in 1b, a weight on the prior), and there the median α is 1.32 (1a) and 1.12 (1b), with median λ of 0.61 and 0.79. The best models win by 156 and 1216 AIC over M2. In Study 1a, where every prior is 50%, this may instead be strength-insensitive updating, which this model cannot represent (see the fits).
2. **The fitted noise is still too small.** People simulated from the fits give split-half reliability of α of 0.64 against 0.55 observed (Augenblick 1a) and 0.79 against 0.63 observed (Augenblick 1b). Every design is scored with φ scaled down until the two match (× 0.64 in 1a, 0.24 in 1b).
3. **Within the fitted range, items capped at 80% measure α well; what the simulation says about 97% items is not usable.** In the worse population, α's reliability is 0.81 for items capped at 80% (S ≤ 1.39) chosen for α, against 0.78 for the current pilot list and 0.65 for the earlier 97%-only test. The last two rest on the model beyond S = 1.75, and the model does not hold there: at Study 1a's strongest evidence (S = 3.00), predicted from each person's weaker trials, the fit expects a mean report of 0.77 with 2% of answers at 97% or more; people give 0.82 and 8%. Fitted to Study 1a's full range instead, the best model (evidence weight + distortion (M4)) gets the mean right (0.84) but expects 25% of answers at 97% or more, and puts a spread at the bound of the search, so it cannot stand in as a population either. So these results neither show that 97% items are worse nor that they are better. The selection still takes the strongest evidence allowed: it rarely picks sources right less than 75 times in 100, so evidence below S = 0.6 would have to be added by rule if the strength-dependent form is to be tested.
4. **α and λ cannot both be measured well per person in 30 items in the Study 1a population.** Chosen for α alone, λ's reliability is 0.17; chosen for both, α 0.72 and λ 0.37. λ is hardest there because people in Study 1a differ little in it; in the Study 1b population the designs chosen for λ reach 0.60–0.75. In each person's posterior α and λ correlate −0.39.
5. **The prior weight is barely measurable, and the data cannot say whether extreme priors help.** γ's reliability is 0.37 for a test chosen for all three parameters with priors of 10–90%, and 0.39 with priors of 2–98% allowed. γ is fitted only from Study 1b's priors of 25%, 33% and 50%, so the second figure rests on the model far outside its data. If people's prior weight really is 1 and the score assumes it (a different simulated population, not a different score for the same people), α's reliability changes by −0.03 to 0.09 across designs.
6. **On items inside the fitted range, the earlier least-squares β tracks α; on strong items the model says it tracks λ, but that reading is an extrapolation.** On the items capped at 80% chosen for α, it correlates 0.84 with a simulated person's true α and 0.32 with their true λ. On the 97%-only test the figures are 0.62 and 0.60, from simulated answers at S = 3.48, beyond any fitted data and where neither fit matches the reports (point 3).

## Model

Symbols as in the analysis plan (`docs/conservatism-v-distortion-analysis-plan.md` §3.1 in evid-reasoning), with γ added:

- belief: logit π₁ = γ · logit(prior) + α · ℓ, where ℓ is the signed log likelihood ratio and S = |ℓ|;
- expected report: μ = λ · π₁ + (1 − λ) / 2;
- report: Beta(μφ, (1 − μ)φ), reports clipped to [0.5%, 99.5%]. Simulated reports are rounded to whole percent.

Every report is fitted: there is no lapse, no repeat-the-prior, evidence-only or 50% component. Each person has their own (log α, log γ, logit λ), drawn from independent normals; φ is one value per dataset.

Strength in this file is S = |log likelihood ratio|. One signal from a source right a times in 100 has S = ln(a / (100 − a)):

| source right | likelihood ratio | S |
|---|---|---|
| 55 in 100 | 1.22 | 0.20 |
| 60 in 100 | 1.50 | 0.41 |
| 65 in 100 | 1.86 | 0.62 |
| 70 in 100 | 2.33 | 0.85 |
| 75 in 100 | 3.00 | 1.10 |
| 80 in 100 | 4.00 | 1.39 |
| 90 in 100 | 9.00 | 2.20 |
| 97 in 100 | 32.33 | 3.48 |

## Where every input comes from

| input | value | comes from |
|---|---|---|
| Augenblick 1a: population means and spreads of log α, logit λ | α median 1.32 (SD of log α 0.71); λ median 0.61 (SD of logit λ 0.22) | empirical-Bayes fit of the full model to the dataset (table below) |
| Augenblick 1a: γ | median 1.24 (SD of log γ 0.28) | borrowed from Augenblick 1b: every prior in Augenblick 1a is 50%, where γ does nothing |
| Augenblick 1a: response noise φ | 12.5 | the same fit, all reports included |
| Augenblick 1b: population means and spreads of log α, logit λ | α median 1.12 (SD of log α 0.62); λ median 0.79 (SD of logit λ 0.65) | empirical-Bayes fit of the full model to the dataset (table below) |
| Augenblick 1b: γ | median 1.24 (SD of log γ 0.28) | the same fit |
| Augenblick 1b: response noise φ | 14.1 | the same fit, all reports included |
| correlations between a person's parameters | 0 | assumed; not estimated |
| noise calibration | φ × 0.64 (Augenblick 1a), 0.24 (Augenblick 1b) | the scale at which people simulated from the fit match the dataset's observed split-half reliability of α (section below); no other calibration |

Data: Augenblick, Lazarus & Thaler (2025) Study 1a (one-card questions, symmetric and asymmetric decks; prior always 50%) and Study 1b (priors 25%, 33%, 50%), trials with S ≤ 1.75 (Study 1b's strongest; Study 1a's one-card questions reach 3.00, fitted separately below). These are the stated-prior datasets the project kept and has not stopped: Enke & Graeber and Hill were stopped on 7 December, and Buser, Dickinson and Powell use the person's own previous report as the prior, which under this model is itself distorted. Two datasets from one paper is a narrow base.

## Which model the data support, with no lapse

Per-person parameters marginalised on a grid; AIC counts the population parameters.

| dataset | model | people | trials | ΔAIC | φ | α median (SD log) | γ median (SD log) | λ median (SD logit) |
|---|---|---|---|---|---|---|---|---|
| Augenblick 1a | evidence weight + distortion (M4) | 552 | 5778 | 0 | 12.5 | 1.32 (0.71) |  | 0.61 (0.22) |
| Augenblick 1a | distortion (M3) | 552 | 5778 | 61 | 11.9 |  |  | 0.39 (5.00) |
| Augenblick 1a | evidence weight (M2) | 552 | 5778 | 156 | 11.9 | 0.67 (0.47) |  |  |
| Augenblick 1a | Bayes (M1) | 552 | 5778 | 1090 | 10.0 |  |  |  |
| Augenblick 1b | evidence + prior weights + distortion | 500 | 7500 | 0 | 14.1 | 1.12 (0.62) | 1.24 (0.28) | 0.79 (0.65) |
| Augenblick 1b | evidence weight + distortion (M4) | 500 | 7500 | 370 | 12.8 | 0.89 (0.63) |  | 0.92 (1.29) |
| Augenblick 1b | evidence + prior weights | 500 | 7500 | 485 | 13.0 | 0.70 (0.45) | 0.82 (0.33) |  |
| Augenblick 1b | evidence weight (M2) | 500 | 7500 | 1216 | 11.4 | 0.71 (0.45) |  |  |
| Augenblick 1b | distortion (M3) | 500 | 7500 | 1504 | 9.8 |  |  | 0.86 (1.09) |
| Augenblick 1b | Bayes (M1) | 500 | 7500 | 2936 | 9.1 |  |  |  |

Study 1a's distortion-only fit (M3) put the spread of logit λ at its upper bound, a sign that a normal spread does not describe it; it is not used. In Study 1a every prior is 50%, so α and λ are told apart only by how the update changes with strength. α above 1 with λ near 0.6 is also how this model represents strength-insensitive updating (over-reaction to weak evidence, under-reaction to strong), which the plan's M5/M6 model directly and this simulation does not include.

## Does the fit hold at strong evidence?

Added after the design review of 7 December, which noted that the verdicts on strong items rested on the model beyond the range it was fitted to (S ≤ 1.75). Study 1a's one-card questions reach S = 3.00, so the same models were also fitted to its full range:

| model (Study 1a, full range) | people | trials | ΔAIC | φ | α median (SD log) | λ median (SD logit) |
|---|---|---|---|---|---|---|
| evidence weight + distortion (M4) | 552 | 6624 | 0 | 9.4 | 0.90 (0.05) | 0.87 (5.00) |
| distortion (M3) | 552 | 6624 | 37 | 9.4 |  | 0.77 (2.07) |
| evidence weight (M2) | 552 | 6624 | 226 | 9.3 | 0.60 (0.47) |  |
| Bayes (M1) | 552 | 6624 | 2164 | 7.7 |  |  |

Spreads at or near the bounds of the search, a sign that a normal spread does not describe the people:

- evidence weight + distortion (M4): SD of log α 0.05, SD of logit λ 5.00 (search bounds 0.03 and 5.00).

Reports by evidence strength, folded so the evidence points toward H. Predicted: each trial's expectation under its person's posterior at the fitted noise. For the capped fit, trials stronger than 1.75 are predicted from each person's weaker trials alone (out of sample). No dataset here reaches the 97% items (S = 3.48).

| fit | dataset | S | in the fit | trials | mean report: observed | predicted | reports of 97% or more: observed | predicted |
|---|---|---|---|---|---|---|---|---|
| S ≤ 1.75 (generates the designs) | Augenblick 1a | 0.00–0.25 | yes | 1717 | 0.544 | 0.532 | 0.3% | 0.0% |
| S ≤ 1.75 (generates the designs) | Augenblick 1a | 0.27–0.50 | yes | 2147 | 0.605 | 0.591 | 0.1% | 0.0% |
| S ≤ 1.75 (generates the designs) | Augenblick 1a | 0.75–1.02 | yes | 1106 | 0.651 | 0.670 | 0.2% | 0.3% |
| S ≤ 1.75 (generates the designs) | Augenblick 1a | 1.25–1.51 | yes | 537 | 0.719 | 0.709 | 0.2% | 0.7% |
| S ≤ 1.75 (generates the designs) | Augenblick 1a | 1.75–1.75 | yes | 271 | 0.754 | 0.739 | 1.5% | 1.1% |
| S ≤ 1.75 (generates the designs) | Augenblick 1a | 2.00–2.00 | no | 263 | 0.786 | 0.751 | 2.7% | 1.3% |
| S ≤ 1.75 (generates the designs) | Augenblick 1a | 2.48–2.50 | no | 288 | 0.815 | 0.764 | 5.9% | 1.6% |
| S ≤ 1.75 (generates the designs) | Augenblick 1a | 3.00–3.00 | no | 295 | 0.816 | 0.766 | 7.8% | 1.7% |
| S ≤ 1.75 (generates the designs) | Augenblick 1b | 0.05–0.20 | yes | 2988 | 0.551 | 0.531 | 0.5% | 0.3% |
| S ≤ 1.75 (generates the designs) | Augenblick 1b | 0.50–0.50 | yes | 1485 | 0.623 | 0.597 | 0.7% | 0.7% |
| S ≤ 1.75 (generates the designs) | Augenblick 1b | 1.25–1.25 | yes | 1534 | 0.711 | 0.708 | 1.1% | 3.2% |
| S ≤ 1.75 (generates the designs) | Augenblick 1b | 1.75–1.75 | yes | 1493 | 0.753 | 0.757 | 1.6% | 5.3% |
| full range (evidence weight + distortion (M4)) | Augenblick 1a | 0.00–0.25 | yes | 1717 | 0.544 | 0.523 | 0.3% | 0.0% |
| full range (evidence weight + distortion (M4)) | Augenblick 1a | 0.27–0.50 | yes | 2147 | 0.605 | 0.572 | 0.1% | 0.0% |
| full range (evidence weight + distortion (M4)) | Augenblick 1a | 0.75–1.02 | yes | 1106 | 0.651 | 0.661 | 0.2% | 0.3% |
| full range (evidence weight + distortion (M4)) | Augenblick 1a | 1.25–1.51 | yes | 537 | 0.719 | 0.718 | 0.2% | 1.5% |
| full range (evidence weight + distortion (M4)) | Augenblick 1a | 1.75–1.75 | yes | 271 | 0.754 | 0.766 | 1.5% | 4.4% |
| full range (evidence weight + distortion (M4)) | Augenblick 1a | 2.00–2.00 | yes | 263 | 0.786 | 0.792 | 2.7% | 7.9% |
| full range (evidence weight + distortion (M4)) | Augenblick 1a | 2.48–2.50 | yes | 288 | 0.815 | 0.825 | 5.9% | 16.7% |
| full range (evidence weight + distortion (M4)) | Augenblick 1a | 3.00–3.00 | yes | 295 | 0.816 | 0.839 | 7.8% | 24.8% |

## Is the fitted model as noisy as people are?

Split-half reliability of each person's α (posterior mean, Spearman–Brown, median of 10 random splits) in the real data and in people simulated from the fit on the same trials. If the fit understated the noise, the simulated value would be higher.

| dataset | trials per person | data | φ × | split-half α (10th–90th percentile) |
|---|---|---|---|---|
| Augenblick 1a | 10 | observed |  | 0.55 (0.52–0.60) |
| Augenblick 1a | 10 | simulated from the fit | 1.00 | 0.64 (0.62–0.66) |
| Augenblick 1a | 10 | simulated from the fit | 0.70 | 0.58 (0.57–0.60) |
| Augenblick 1a | 10 | simulated from the fit | 0.50 | 0.48 (0.43–0.51) |
| Augenblick 1a | 10 | simulated from the fit | 0.35 | 0.42 (0.37–0.47) |
| Augenblick 1a | 10 | simulated from the fit | 0.25 | 0.39 (0.35–0.42) |
| Augenblick 1a | 10 | simulated from the fit | 0.18 | 0.39 (0.33–0.42) |
| Augenblick 1b | 15 | observed |  | 0.63 (0.60–0.65) |
| Augenblick 1b | 15 | simulated from the fit | 1.00 | 0.79 (0.78–0.81) |
| Augenblick 1b | 15 | simulated from the fit | 0.70 | 0.78 (0.76–0.80) |
| Augenblick 1b | 15 | simulated from the fit | 0.50 | 0.76 (0.74–0.77) |
| Augenblick 1b | 15 | simulated from the fit | 0.35 | 0.68 (0.66–0.70) |
| Augenblick 1b | 15 | simulated from the fit | 0.25 | 0.63 (0.61–0.65) |
| Augenblick 1b | 15 | simulated from the fit | 0.18 | 0.59 (0.57–0.60) |

Calibrated noise: φ multiplied by 0.64 in Augenblick 1a, 0.24 in Augenblick 1b, the scale at which the simulated split-half matches the observed one. The designs below are scored at the calibrated noise unless the column says otherwise. This replaces the calibration factor k of the earlier analysis: the noise itself is raised, inside the generating model, so every design is scored with the same, noisier people.

## Designs

Selected designs were built from the candidate grid one item at a time (each item at most twice), choosing the item that most raises the objective in the worse-served of the two populations, by Fisher information. Every design was then scored by simulating 1,000 people per population and computing each person's grid posterior.

| design | priors | at 50% | uninformative | median S | max S |
|---|---|---|---|---|---|
| earlier robust test (97% only, priors 10–80%) | 10%–80% | 4 | 0 | 3.48 | 3.48 |
| current pilot list (75–97%, priors 20–80%) | 20%–80% | 0 | 0 | 2.2 | 3.48 |
| balanced: priors 10/30/50/70/90 × 60/70/80% × for/against | 10%–90% | 6 | 0 | 0.85 | 1.39 |
| selected for α: ≤ 80%, priors 10–90% | 10%–90% | 8 | 0 | 1.39 | 1.39 |
| selected for α and λ: ≤ 80%, priors 10–90% | 10%–90% | 4 | 0 | 1.39 | 1.39 |
| selected for α and λ: ≤ 90%, priors 10–90% | 10%–90% | 0 | 0 | 2.2 | 2.2 |
| selected for all three: ≤ 80%, priors 10–90% | 10%–90% | 4 | 2 | 1.39 | 1.39 |
| selected for all three: ≤ 80%, priors 2–98% | 2%–98% | 4 | 3 | 1.39 | 1.39 |

### Reliability of each person's parameters (30 trials)

Reliability = 1 − mean posterior variance / population variance, at the calibrated noise; worse of the two populations, then each population. "γ" says whether each person's prior weight is estimated or the stated prior is taken as exact (and people are simulated that way).

| design | γ | α | λ | γ (prior weight) | α per population (1a / 1b) | λ per population | α at the fitted noise | n for r = .5 (α) |
|---|---|---|---|---|---|---|---|---|
| earlier robust test (97% only, priors 10–80%) | estimated | 0.65 | 0.43 | 0.11 | 0.65 / 0.65 | 0.43 / 0.73 | 0.69 | 73 |
| earlier robust test (97% only, priors 10–80%) | fixed at 1 | 0.62 | 0.42 |  | 0.62 / 0.64 | 0.42 / 0.73 | 0.66 | 81 |
| current pilot list (75–97%, priors 20–80%) | estimated | 0.78 | 0.36 | 0.20 | 0.83 / 0.78 | 0.36 / 0.65 | 0.86 | 50 |
| current pilot list (75–97%, priors 20–80%) | fixed at 1 | 0.80 | 0.36 |  | 0.84 / 0.80 | 0.36 / 0.65 | 0.88 | 47 |
| balanced: priors 10/30/50/70/90 × 60/70/80% × for/against | estimated | 0.69 | 0.27 | 0.35 | 0.80 / 0.69 | 0.27 / 0.54 | 0.84 | 63 |
| balanced: priors 10/30/50/70/90 × 60/70/80% × for/against | fixed at 1 | 0.76 | 0.30 |  | 0.84 / 0.76 | 0.30 / 0.59 | 0.89 | 52 |
| selected for α: ≤ 80%, priors 10–90% | estimated | 0.81 | 0.17 | 0.34 | 0.86 / 0.81 | 0.17 / 0.29 | 0.89 | 46 |
| selected for α: ≤ 80%, priors 10–90% | fixed at 1 | 0.85 | 0.19 |  | 0.89 / 0.85 | 0.19 / 0.30 | 0.92 | 42 |
| selected for α and λ: ≤ 80%, priors 10–90% | estimated | 0.72 | 0.37 | 0.26 | 0.81 / 0.72 | 0.37 / 0.68 | 0.85 | 58 |
| selected for α and λ: ≤ 80%, priors 10–90% | fixed at 1 | 0.79 | 0.39 |  | 0.85 / 0.79 | 0.39 / 0.71 | 0.89 | 48 |
| selected for α and λ: ≤ 90%, priors 10–90% | estimated | 0.75 | 0.42 | 0.26 | 0.82 / 0.75 | 0.42 / 0.75 | 0.86 | 54 |
| selected for α and λ: ≤ 90%, priors 10–90% | fixed at 1 | 0.82 | 0.43 |  | 0.88 / 0.82 | 0.43 / 0.77 | 0.91 | 44 |
| selected for all three: ≤ 80%, priors 10–90% | estimated | 0.73 | 0.30 | 0.37 | 0.81 / 0.73 | 0.30 / 0.60 | 0.85 | 58 |
| selected for all three: ≤ 80%, priors 10–90% | fixed at 1 | 0.81 | 0.34 |  | 0.88 / 0.81 | 0.34 / 0.65 | 0.91 | 46 |
| selected for all three: ≤ 80%, priors 2–98% | estimated | 0.73 | 0.37 | 0.39 | 0.81 / 0.73 | 0.37 / 0.74 | 0.84 | 58 |
| selected for all three: ≤ 80%, priors 2–98% | fixed at 1 | 0.82 | 0.39 |  | 0.88 / 0.82 | 0.39 / 0.76 | 0.91 | 45 |

"n for r = .5" is the number of people needed to detect a true correlation of 0.5 between α in two blocks of this design (two-sided 5%, power 0.8), with the observed correlation attenuated by the worse population's reliability.

### How strongly the estimates trade off, and what the earlier score measured

Posterior correlation: the mean, across people, of the correlation between two parameters in one person's posterior (0 means the design separates them). Least-squares β is the earlier score (regression of report log-odds on prior log-odds and ℓ, no intercept); the last two columns are its rank correlations, across simulated people, with their true α and true λ. Worse population (largest absolute value) shown.

| design | posterior corr α–λ | α–γ | γ–λ | least-squares β with true α | with true λ |
|---|---|---|---|---|---|
| earlier robust test (97% only, priors 10–80%) | −0.45 | 0.36 | −0.20 | 0.62 | 0.60 |
| current pilot list (75–97%, priors 20–80%) | −0.48 | 0.49 | −0.27 | 0.69 | 0.54 |
| balanced: priors 10/30/50/70/90 × 60/70/80% × for/against | −0.34 | 0.49 | −0.47 | 0.76 | 0.31 |
| selected for α: ≤ 80%, priors 10–90% | −0.44 | 0.53 | −0.33 | 0.84 | 0.32 |
| selected for α and λ: ≤ 80%, priors 10–90% | −0.39 | 0.50 | −0.43 | 0.82 | 0.31 |
| selected for α and λ: ≤ 90%, priors 10–90% | −0.38 | 0.60 | −0.36 | 0.78 | 0.37 |
| selected for all three: ≤ 80%, priors 10–90% | −0.35 | 0.57 | −0.48 | 0.80 | 0.31 |
| selected for all three: ≤ 80%, priors 2–98% | −0.23 | 0.60 | −0.37 | 0.75 | 0.22 |

### The selected items

- **selected for α: ≤ 80%, priors 10–90%** (prior/source accuracy × trials, for and against pooled): 10%/75%×1, 10%/80%×1, 20%/80%×2, 30%/80%×2, 40%/75%×2, 40%/80%×4, 50%/75%×4, 50%/80%×4, 60%/75%×2, 60%/80%×4, 70%/80%×2, 80%/80%×1, 90%/70%×1
- **selected for α and λ: ≤ 80%, priors 10–90%** (prior/source accuracy × trials, for and against pooled): 10%/70%×3, 10%/75%×2, 10%/80%×4, 20%/80%×3, 30%/80%×2, 40%/80%×2, 50%/80%×4, 60%/80%×2, 80%/80%×1, 90%/65%×1, 90%/70%×2, 90%/75%×2, 90%/80%×2
- **selected for α and λ: ≤ 90%, priors 10–90%** (prior/source accuracy × trials, for and against pooled): 10%/60%×1, 10%/70%×1, 10%/80%×4, 10%/85%×2, 10%/90%×4, 20%/90%×2, 30%/90%×2, 40%/90%×2, 60%/90%×2, 70%/90%×2, 80%/90%×2, 90%/80%×2, 90%/85%×2, 90%/90%×2
- **selected for all three: ≤ 80%, priors 10–90%** (prior/source accuracy × trials, for and against pooled): 10%/55%×2, 10%/60%×2, 10%/70%×1, 10%/75%×2, 10%/80%×4, 20%/none×2, 20%/80%×2, 40%/80%×3, 50%/80%×4, 60%/80%×1, 80%/80%×1, 90%/65%×2, 90%/75%×1, 90%/80%×3
- **selected for all three: ≤ 80%, priors 2–98%** (prior/source accuracy × trials, for and against pooled): 2%/65%×1, 2%/75%×2, 2%/80%×4, 10%/60%×1, 10%/80%×2, 20%/none×2, 20%/80%×2, 30%/80%×2, 40%/80%×2, 50%/80%×4, 80%/none×1, 80%/80%×1, 95%/70%×1, 95%/80%×1, 98%/75%×2, 98%/80%×2
