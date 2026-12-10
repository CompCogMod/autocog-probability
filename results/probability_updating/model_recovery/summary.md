# Can M1–M6 be recovered, and under what response noise?

Simulated people from each of the analysis plan's six models (§3.1–3.2, stated prior taken as exact; population values from the fits to Augenblick Study 1b) answer 30 items built to the plan's §3.4 requirements. Their reports carry one of four kinds of noise at three levels. Each dataset (200 people, 6 replications per cell) is fitted with all six models under the matching noise family (where one is fitted) and under the plan's Beta model. Script: `scripts/recover_conservatism_models.py`; design-simulation fits it borrows from: `scripts/design_conservatism_distortion.py`.

## What this shows

This simulation is exploratory and sits in autocog; the conditions of the plan's own design simulation (plan §7) are Derek's to set. Unless a point says otherwise, results are from the run with censored ends (`recovery.csv`); the first run is `recovery_clipped.csv`.

1. **How the fit treats the ends of the scale decides whether λ can be tested.** The first run clipped every report to [0.5%, 99.5%] and used densities. Data from the models without distortion then went to the same model plus λ: with the matching noise family and whole-percent answers, AIC picked the generating model in only M1 13%, M2 2%, M5 6% of datasets, by a median lead of about 213 AIC points for a λ of 0.975. A Bayesian at a 95% prior who sees the strongest evidence should answer 99%, and whole-percent answers clipped at the ends cannot carry that tail. The check below (Beta noise, as-fitted level) shows the cause: without rounding λ's lead falls to 4 to 10 AIC points, and without the 5% and 95% priors to 0 to 3. Treating a report within 2 points of 0 or 100 as the interval it was rounded from (censored) turns it into a loss of 4 to 8 points, about the 4 that λ's two parameters cost, with λ fitted at 0.999. Clipping also shrank the spread of λ under Beta noise (SD of logit λ 1.29, 1.11, 0.79 at low, as-fitted and high noise against 1.44 true). The design has no 97% items: the 5% and 95% priors of this design are enough to cause this (plan §3.4 asks only for priors away from 50%; the 5–95% range is from the design-criteria document). The λ estimates from the Study 1b fits used the same clipping and have not been rechecked.
2. **With whole-percent answers, censored ends and the right noise family, AIC recovers all six models.** Over Beta, logit-normal and rising logit-normal noise at all three levels, AIC picks the generating model in 93% of datasets (M1 91%, M2 96%, M3 85%, M4 89%, M5 94%, M6 100%). The worst cell is M3 under logit-normal, rising with strength noise at the as-fitted level (50%, 3 of 6 datasets, going to M4; with 6 replications a cell's share moves in steps of 17%). The errors that remain add a parameter: M3 data go to M4, M4 to M6, M1 to M3. **These shares are for AIC on the marginal likelihood** (people integrated out, 2 points per population parameter), **and for the nested pairs the penalty does most of the work.** When the smaller model of a nested pair (M1/M3, M2/M4, M5/M6, M3/M4, M4/M6) generated the data, the larger model's log marginal likelihood is a median -0.83 to -0.13 from the smaller one's and higher in 30%–44% of datasets. The plan compares models by PSIS-LOO (§3.6), which has no fixed penalty and no stated rule for a difference near zero, so these recoveries of the simpler model do not carry over to it. The results with large margins do: the ends of the scale (point 1) and the wrong noise family (point 4).
3. **Answers heaped on 5 and 10 points bring the false λ back.** The fit takes every answer as rounded to the whole percent. With 54% of answers rounded to 5 or 10 points and 3% random answers, data without distortion are recovered in 0%, 17%, 83% of datasets at low, as-fitted and high noise; the rest go to the same model plus λ. Data with λ are still recovered. Heaping would need its own part of the response model (answers as intervals of the width people rounded to) before λ is compared.
4. **The wrong noise family overturns the comparison, whatever its level.** Fitting Beta to logit-normal data picks a model with λ in 100% of datasets (data without distortion included: 100% with constant logit-normal noise). When the noise rises with strength, the Beta fit calls 99% of datasets M6. Which family fits people's answers has to be settled before the models are compared; the level of the noise matters much less.
5. **A person's k and λ are measurable; β barely.** Fitting the generating model with the matching noise family, mean r² runs from 0.68 to 0.93 for k, 0.69 to 0.96 for λ and 0.11 to 0.50 for β across noise types and levels (low noise best). Strength runs only from 0 to 1.6 here, so there is little room to see the curve of the update.
6. **Population values are recovered.** Fitted medians are within 0.07 of the true ones (natural scale, mean over replications, every condition). With censored ends the SD of logit λ in M6 is 1.40–1.62 with the matching noise family (mean over replications) against 1.44 true. Beta fitted to logit-normal data underestimates it: 0.86–1.25.

### The ends of the scale

Beta noise at the as-fitted level, fitted with Beta; 4 replications of 3 generating models without distortion, each fitted as generated and with λ added. A negative AIC difference means the model with λ wins (it pays 4 points for its 2 extra parameters).

| reports | items | generating | median AIC (with λ − without) | median fitted λ |
|---|---|---|---|---|
| whole percent, clipped to [0.5%, 99.5%] | 30 | M1 | −239 | 0.975 |
| whole percent, clipped to [0.5%, 99.5%] | 30 | M2 | −170 | 0.979 |
| whole percent, clipped to [0.5%, 99.5%] | 30 | M5 | −213 | 0.975 |
| not rounded (clipped to [10⁻⁶, 1 − 10⁻⁶]) | 30 | M1 | −4 | 0.996 |
| not rounded (clipped to [10⁻⁶, 1 − 10⁻⁶]) | 30 | M2 | −6 | 0.997 |
| not rounded (clipped to [10⁻⁶, 1 − 10⁻⁶]) | 30 | M5 | −10 | 0.995 |
| whole percent, items at 5% and 95% priors dropped | 18 | M1 | −0 | 0.993 |
| whole percent, items at 5% and 95% priors dropped | 18 | M2 | −3 | 0.988 |
| whole percent, items at 5% and 95% priors dropped | 18 | M5 | −2 | 0.988 |
| whole percent, reports within 2 points of 0 or 100 censored | 30 | M1 | 8 | 0.999 |
| whole percent, reports within 2 points of 0 or 100 censored | 30 | M2 | 7 | 0.999 |
| whole percent, reports within 2 points of 0 or 100 censored | 30 | M5 | 4 | 0.999 |

## Design

Every prior with every strength, one item each (30 items). Evidence points toward the event; by symmetry, at priors below 50% that is evidence against the prior and above 50% evidence with it.

| priors | sources right (in 100) | S |
|---|---|---|
| 5%, 20%, 50%, 80%, 95% | 50, 55, 60, 67, 75, 83 | 0.00, 0.20, 0.41, 0.69, 1.10, 1.61 |

## Generating populations (Study 1b fits, Beta noise)

| model | k (α) median (SD log) | λ median (SD logit) | β median (SD log) |
|---|---|---|---|
| Bayes (M1) | fixed at 1 | fixed at 1 | fixed at 1 |
| evidence weight (M2) | 0.71 (0.45) | fixed at 1 | fixed at 1 |
| distortion (M3) | fixed at 1 | 0.86 (1.09) | fixed at 1 |
| evidence weight + distortion (M4) | 0.89 (0.63) | 0.92 (1.29) | fixed at 1 |
| strength-dependent (M5) | 0.79 (0.41) | fixed at 1 | 0.64 (0.32) |
| strength-dependent + distortion (M6) | 0.92 (0.51) | 0.94 (1.44) | 0.69 (0.25) |

Correlations between a person's parameters are 0. Only the noise differs between conditions; the same simulated people are used in every noise condition.

## Noise

Levels are set by the SD of a report whose expected value is 50%.

| noise | low (SD 0.09) | as fitted (0.135) | high (0.20) | notes |
|---|---|---|---|---|
| Beta | φ = 29.86 | φ = 12.72 | φ = 5.25 | precision φ; the plan's model of record |
| logit-normal | σ = 0.37 | σ = 0.58 | σ = 0.95 | SD σ on the logit scale, centred so the model gives the mean report |
| logit-normal, rising with strength | σ = 0.37 | σ = 0.58 | σ = 0.95 | σ at S = 1; σ(S) = σ · max(S, 0.05)^0.25 |
| Beta, rounded, 3% random | φ = 29.86 | φ = 12.72 | φ = 5.25 | φ; then 3% of reports uniform, and each report rounded to 1, 5 or 10 points (46%, 29%, 25%) |

All other reports are rounded to whole percent. The fits take a report within 2 points of 0 or 100 as the probability of the interval it was rounded from ([r − 0.5, r + 0.5]%, with [0, 0.5]% and [99.5, 100]% at the ends) and every other report by its density. They assume whole-percent rounding even where reports were rounded to 5 or 10 points.

## Which model AIC picks

Share of datasets in which the generating model has the lowest AIC, and in brackets the median AIC lead of the best rival over it when it loses (0 when it wins).

| noise | level | fitted with | M1 | M2 | M3 | M4 | M5 | M6 |
|---|---|---|---|---|---|---|---|---|
| Beta | low | Beta | 83% (2) | 100% | 67% (1) | 100% | 83% (1) | 100% |
| Beta | as fitted | Beta | 83% (1) | 100% | 100% | 83% (1) | 100% | 100% |
| Beta | high | Beta | 83% (1) | 100% | 83% (0) | 67% (0) | 100% | 100% |
| logit-normal | low | logit-normal | 83% (0) | 100% | 100% | 100% | 100% | 100% |
| logit-normal | low | Beta | 0% (106) | 0% (68) | 83% (10) | 50% (4) | 0% (72) | 100% |
| logit-normal | as fitted | logit-normal | 100% | 83% (0) | 100% | 100% | 100% | 100% |
| logit-normal | as fitted | Beta | 0% (211) | 0% (160) | 33% (3) | 67% (2) | 0% (172) | 100% |
| logit-normal | high | logit-normal | 100% | 83% (2) | 83% (11) | 100% | 100% | 100% |
| logit-normal | high | Beta | 0% (305) | 0% (285) | 33% (1) | 100% | 0% (256) | 100% |
| logit-normal, rising with strength | low | logit-normal, rising | 100% | 100% | 100% | 83% (4) | 100% | 100% |
| logit-normal, rising with strength | low | Beta | 0% (165) | 0% (63) | 0% (54) | 0% (10) | 0% (38) | 100% |
| logit-normal, rising with strength | as fitted | logit-normal, rising | 100% | 100% | 50% (1) | 83% (3) | 100% | 100% |
| logit-normal, rising with strength | as fitted | Beta | 0% (237) | 0% (115) | 0% (70) | 0% (21) | 0% (112) | 100% |
| logit-normal, rising with strength | high | logit-normal, rising | 83% (1) | 100% | 83% (0) | 83% (1) | 67% (1) | 100% |
| logit-normal, rising with strength | high | Beta | 0% (309) | 0% (225) | 0% (41) | 0% (9) | 0% (218) | 100% |
| Beta, rounded, 3% random | low | Beta | 0% (16) | 0% (21) | 83% (11) | 83% (4) | 0% (22) | 100% |
| Beta, rounded, 3% random | as fitted | Beta | 17% (6) | 17% (3) | 100% | 100% | 17% (11) | 100% |
| Beta, rounded, 3% random | high | Beta | 83% (4) | 83% (0) | 83% (6) | 100% | 83% (5) | 100% |

### What it picks instead

Models chosen, counted over replications, where the generating model was not picked.

| noise | level | fitted with | generating | chosen instead |
|---|---|---|---|---|
| Beta | low | Beta | M1 | M3 × 1 |
| Beta | low | Beta | M3 | M4 × 2 |
| Beta | low | Beta | M5 | M6 × 1 |
| Beta | as fitted | Beta | M1 | M2 × 1 |
| Beta | as fitted | Beta | M4 | M6 × 1 |
| Beta | high | Beta | M1 | M2 × 1 |
| Beta | high | Beta | M3 | M4 × 1 |
| Beta | high | Beta | M4 | M6 × 2 |
| logit-normal | low | logit-normal | M1 | M3 × 1 |
| logit-normal | low | Beta | M1 | M3 × 4, M6 × 1, M4 × 1 |
| logit-normal | low | Beta | M2 | M6 × 4, M4 × 2 |
| logit-normal | low | Beta | M3 | M4 × 1 |
| logit-normal | low | Beta | M4 | M6 × 3 |
| logit-normal | low | Beta | M5 | M6 × 6 |
| logit-normal | as fitted | logit-normal | M2 | M5 × 1 |
| logit-normal | as fitted | Beta | M1 | M6 × 3, M3 × 2, M4 × 1 |
| logit-normal | as fitted | Beta | M2 | M6 × 4, M4 × 2 |
| logit-normal | as fitted | Beta | M3 | M4 × 3, M6 × 1 |
| logit-normal | as fitted | Beta | M4 | M6 × 2 |
| logit-normal | as fitted | Beta | M5 | M6 × 6 |
| logit-normal | high | logit-normal | M2 | M4 × 1 |
| logit-normal | high | logit-normal | M3 | M4 × 1 |
| logit-normal | high | Beta | M1 | M6 × 2, M4 × 2, M3 × 2 |
| logit-normal | high | Beta | M2 | M4 × 5, M6 × 1 |
| logit-normal | high | Beta | M3 | M4 × 3, M6 × 1 |
| logit-normal | high | Beta | M5 | M6 × 6 |
| logit-normal, rising with strength | low | logit-normal, rising | M4 | M6 × 1 |
| logit-normal, rising with strength | low | Beta | M1 | M6 × 6 |
| logit-normal, rising with strength | low | Beta | M2 | M6 × 6 |
| logit-normal, rising with strength | low | Beta | M3 | M6 × 6 |
| logit-normal, rising with strength | low | Beta | M4 | M6 × 6 |
| logit-normal, rising with strength | low | Beta | M5 | M6 × 6 |
| logit-normal, rising with strength | as fitted | logit-normal, rising | M3 | M4 × 2, M6 × 1 |
| logit-normal, rising with strength | as fitted | logit-normal, rising | M4 | M6 × 1 |
| logit-normal, rising with strength | as fitted | Beta | M1 | M6 × 6 |
| logit-normal, rising with strength | as fitted | Beta | M2 | M6 × 6 |
| logit-normal, rising with strength | as fitted | Beta | M3 | M6 × 6 |
| logit-normal, rising with strength | as fitted | Beta | M4 | M6 × 6 |
| logit-normal, rising with strength | as fitted | Beta | M5 | M6 × 6 |
| logit-normal, rising with strength | high | logit-normal, rising | M1 | M3 × 1 |
| logit-normal, rising with strength | high | logit-normal, rising | M3 | M4 × 1 |
| logit-normal, rising with strength | high | logit-normal, rising | M4 | M6 × 1 |
| logit-normal, rising with strength | high | logit-normal, rising | M5 | M6 × 2 |
| logit-normal, rising with strength | high | Beta | M1 | M6 × 6 |
| logit-normal, rising with strength | high | Beta | M2 | M6 × 6 |
| logit-normal, rising with strength | high | Beta | M3 | M6 × 5, M4 × 1 |
| logit-normal, rising with strength | high | Beta | M4 | M6 × 6 |
| logit-normal, rising with strength | high | Beta | M5 | M6 × 6 |
| Beta, rounded, 3% random | low | Beta | M1 | M3 × 6 |
| Beta, rounded, 3% random | low | Beta | M2 | M4 × 6 |
| Beta, rounded, 3% random | low | Beta | M3 | M6 × 1 |
| Beta, rounded, 3% random | low | Beta | M4 | M6 × 1 |
| Beta, rounded, 3% random | low | Beta | M5 | M6 × 6 |
| Beta, rounded, 3% random | as fitted | Beta | M1 | M3 × 5 |
| Beta, rounded, 3% random | as fitted | Beta | M2 | M4 × 5 |
| Beta, rounded, 3% random | as fitted | Beta | M5 | M6 × 5 |
| Beta, rounded, 3% random | high | Beta | M1 | M3 × 1 |
| Beta, rounded, 3% random | high | Beta | M2 | M4 × 1 |
| Beta, rounded, 3% random | high | Beta | M3 | M6 × 1 |
| Beta, rounded, 3% random | high | Beta | M5 | M6 × 1 |

## How well each person's parameters are recovered

Fitting the generating model. r² is the squared correlation between a person's posterior mean and their true value (z scale), averaged over replications; the reliability of plan §6 is in `recovery.csv`.

| noise | level | fitted with | M2: k (α in M2/M4) | M3: λ | M4: k (α in M2/M4) | M4: λ | M5: k (α in M2/M4) | M5: β | M6: k (α in M2/M4) | M6: λ | M6: β |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Beta | low | Beta | 0.90 | 0.91 | 0.92 | 0.87 | 0.88 | 0.40 | 0.91 | 0.84 | 0.29 |
| Beta | as fitted | Beta | 0.80 | 0.86 | 0.85 | 0.83 | 0.80 | 0.26 | 0.83 | 0.79 | 0.18 |
| Beta | high | Beta | 0.69 | 0.79 | 0.77 | 0.77 | 0.71 | 0.17 | 0.72 | 0.72 | 0.11 |
| logit-normal | low | logit-normal | 0.93 | 0.97 | 0.94 | 0.95 | 0.93 | 0.49 | 0.92 | 0.93 | 0.37 |
| logit-normal | low | Beta | 0.91 | 0.95 | 0.93 | 0.93 | 0.91 | 0.43 | 0.92 | 0.91 | 0.34 |
| logit-normal | as fitted | logit-normal | 0.87 | 0.93 | 0.89 | 0.90 | 0.86 | 0.34 | 0.84 | 0.88 | 0.22 |
| logit-normal | as fitted | Beta | 0.84 | 0.90 | 0.89 | 0.86 | 0.83 | 0.29 | 0.83 | 0.84 | 0.20 |
| logit-normal | high | logit-normal | 0.77 | 0.86 | 0.79 | 0.83 | 0.75 | 0.17 | 0.75 | 0.80 | 0.10 |
| logit-normal | high | Beta | 0.73 | 0.82 | 0.77 | 0.78 | 0.71 | 0.14 | 0.73 | 0.77 | 0.09 |
| logit-normal, rising with strength | low | logit-normal, rising | 0.93 | 0.97 | 0.93 | 0.96 | 0.92 | 0.61 | 0.91 | 0.95 | 0.40 |
| logit-normal, rising with strength | low | Beta | 0.90 | 0.96 | 0.92 | 0.94 | 0.90 | 0.51 | 0.90 | 0.92 | 0.35 |
| logit-normal, rising with strength | as fitted | logit-normal, rising | 0.87 | 0.95 | 0.86 | 0.93 | 0.86 | 0.41 | 0.84 | 0.90 | 0.26 |
| logit-normal, rising with strength | as fitted | Beta | 0.84 | 0.92 | 0.84 | 0.90 | 0.83 | 0.33 | 0.82 | 0.86 | 0.23 |
| logit-normal, rising with strength | high | logit-normal, rising | 0.76 | 0.90 | 0.79 | 0.86 | 0.73 | 0.24 | 0.75 | 0.84 | 0.15 |
| logit-normal, rising with strength | high | Beta | 0.70 | 0.85 | 0.76 | 0.81 | 0.68 | 0.17 | 0.72 | 0.80 | 0.12 |
| Beta, rounded, 3% random | low | Beta | 0.82 | 0.86 | 0.85 | 0.81 | 0.80 | 0.24 | 0.85 | 0.79 | 0.18 |
| Beta, rounded, 3% random | as fitted | Beta | 0.76 | 0.81 | 0.82 | 0.77 | 0.72 | 0.16 | 0.77 | 0.73 | 0.12 |
| Beta, rounded, 3% random | high | Beta | 0.68 | 0.74 | 0.73 | 0.67 | 0.63 | 0.12 | 0.67 | 0.65 | 0.09 |

## Are the population values recovered?

Fitting the generating model: the fitted population median against the true one (natural scale), and the fitted spread against the true one, averaged over replications.

| noise | level | fitted with | model | parameter | median: true | fitted | spread: true | fitted |
|---|---|---|---|---|---|---|---|---|
| Beta | low | Beta | M2 | k (α in M2/M4) | 0.71 | 0.72 | 0.45 | 0.47 |
| Beta | low | Beta | M3 | λ | 0.86 | 0.86 | 1.09 | 1.08 |
| Beta | low | Beta | M4 | k (α in M2/M4) | 0.89 | 0.92 | 0.63 | 0.63 |
| Beta | low | Beta | M4 | λ | 0.92 | 0.91 | 1.29 | 1.25 |
| Beta | low | Beta | M5 | k (α in M2/M4) | 0.79 | 0.80 | 0.41 | 0.41 |
| Beta | low | Beta | M5 | β | 0.64 | 0.63 | 0.32 | 0.31 |
| Beta | low | Beta | M6 | k (α in M2/M4) | 0.92 | 0.93 | 0.51 | 0.50 |
| Beta | low | Beta | M6 | λ | 0.94 | 0.93 | 1.44 | 1.44 |
| Beta | low | Beta | M6 | β | 0.69 | 0.67 | 0.25 | 0.25 |
| Beta | as fitted | Beta | M2 | k (α in M2/M4) | 0.71 | 0.72 | 0.45 | 0.47 |
| Beta | as fitted | Beta | M3 | λ | 0.86 | 0.86 | 1.09 | 1.07 |
| Beta | as fitted | Beta | M4 | k (α in M2/M4) | 0.89 | 0.92 | 0.63 | 0.63 |
| Beta | as fitted | Beta | M4 | λ | 0.92 | 0.91 | 1.29 | 1.30 |
| Beta | as fitted | Beta | M5 | k (α in M2/M4) | 0.79 | 0.80 | 0.41 | 0.42 |
| Beta | as fitted | Beta | M5 | β | 0.64 | 0.62 | 0.32 | 0.35 |
| Beta | as fitted | Beta | M6 | k (α in M2/M4) | 0.92 | 0.92 | 0.51 | 0.50 |
| Beta | as fitted | Beta | M6 | λ | 0.94 | 0.93 | 1.44 | 1.47 |
| Beta | as fitted | Beta | M6 | β | 0.69 | 0.68 | 0.25 | 0.29 |
| Beta | high | Beta | M2 | k (α in M2/M4) | 0.71 | 0.73 | 0.45 | 0.45 |
| Beta | high | Beta | M3 | λ | 0.86 | 0.86 | 1.09 | 1.07 |
| Beta | high | Beta | M4 | k (α in M2/M4) | 0.89 | 0.94 | 0.63 | 0.61 |
| Beta | high | Beta | M4 | λ | 0.92 | 0.91 | 1.29 | 1.24 |
| Beta | high | Beta | M5 | k (α in M2/M4) | 0.79 | 0.80 | 0.41 | 0.42 |
| Beta | high | Beta | M5 | β | 0.64 | 0.64 | 0.32 | 0.32 |
| Beta | high | Beta | M6 | k (α in M2/M4) | 0.92 | 0.93 | 0.51 | 0.49 |
| Beta | high | Beta | M6 | λ | 0.94 | 0.93 | 1.44 | 1.47 |
| Beta | high | Beta | M6 | β | 0.69 | 0.69 | 0.25 | 0.22 |
| logit-normal | low | logit-normal | M2 | k (α in M2/M4) | 0.71 | 0.73 | 0.45 | 0.46 |
| logit-normal | low | logit-normal | M3 | λ | 0.86 | 0.86 | 1.09 | 1.12 |
| logit-normal | low | logit-normal | M4 | k (α in M2/M4) | 0.89 | 0.91 | 0.63 | 0.63 |
| logit-normal | low | logit-normal | M4 | λ | 0.92 | 0.91 | 1.29 | 1.26 |
| logit-normal | low | logit-normal | M5 | k (α in M2/M4) | 0.79 | 0.80 | 0.41 | 0.40 |
| logit-normal | low | logit-normal | M5 | β | 0.64 | 0.63 | 0.32 | 0.32 |
| logit-normal | low | logit-normal | M6 | k (α in M2/M4) | 0.92 | 0.93 | 0.51 | 0.51 |
| logit-normal | low | logit-normal | M6 | λ | 0.94 | 0.93 | 1.44 | 1.40 |
| logit-normal | low | logit-normal | M6 | β | 0.69 | 0.68 | 0.25 | 0.24 |
| logit-normal | low | Beta | M2 | k (α in M2/M4) | 0.71 | 0.72 | 0.45 | 0.47 |
| logit-normal | low | Beta | M3 | λ | 0.86 | 0.85 | 1.09 | 0.99 |
| logit-normal | low | Beta | M4 | k (α in M2/M4) | 0.89 | 0.91 | 0.63 | 0.64 |
| logit-normal | low | Beta | M4 | λ | 0.92 | 0.90 | 1.29 | 1.07 |
| logit-normal | low | Beta | M5 | k (α in M2/M4) | 0.79 | 0.79 | 0.41 | 0.41 |
| logit-normal | low | Beta | M5 | β | 0.64 | 0.62 | 0.32 | 0.36 |
| logit-normal | low | Beta | M6 | k (α in M2/M4) | 0.92 | 0.92 | 0.51 | 0.52 |
| logit-normal | low | Beta | M6 | λ | 0.94 | 0.92 | 1.44 | 1.16 |
| logit-normal | low | Beta | M6 | β | 0.69 | 0.68 | 0.25 | 0.28 |
| logit-normal | as fitted | logit-normal | M2 | k (α in M2/M4) | 0.71 | 0.73 | 0.45 | 0.47 |
| logit-normal | as fitted | logit-normal | M3 | λ | 0.86 | 0.86 | 1.09 | 1.13 |
| logit-normal | as fitted | logit-normal | M4 | k (α in M2/M4) | 0.89 | 0.92 | 0.63 | 0.64 |
| logit-normal | as fitted | logit-normal | M4 | λ | 0.92 | 0.91 | 1.29 | 1.26 |
| logit-normal | as fitted | logit-normal | M5 | k (α in M2/M4) | 0.79 | 0.81 | 0.41 | 0.40 |
| logit-normal | as fitted | logit-normal | M5 | β | 0.64 | 0.63 | 0.32 | 0.31 |
| logit-normal | as fitted | logit-normal | M6 | k (α in M2/M4) | 0.92 | 0.93 | 0.51 | 0.49 |
| logit-normal | as fitted | logit-normal | M6 | λ | 0.94 | 0.93 | 1.44 | 1.42 |
| logit-normal | as fitted | logit-normal | M6 | β | 0.69 | 0.70 | 0.25 | 0.18 |
| logit-normal | as fitted | Beta | M2 | k (α in M2/M4) | 0.71 | 0.71 | 0.45 | 0.48 |
| logit-normal | as fitted | Beta | M3 | λ | 0.86 | 0.83 | 1.09 | 0.90 |
| logit-normal | as fitted | Beta | M4 | k (α in M2/M4) | 0.89 | 0.91 | 0.63 | 0.65 |
| logit-normal | as fitted | Beta | M4 | λ | 0.92 | 0.89 | 1.29 | 0.96 |
| logit-normal | as fitted | Beta | M5 | k (α in M2/M4) | 0.79 | 0.78 | 0.41 | 0.42 |
| logit-normal | as fitted | Beta | M5 | β | 0.64 | 0.62 | 0.32 | 0.38 |
| logit-normal | as fitted | Beta | M6 | k (α in M2/M4) | 0.92 | 0.93 | 0.51 | 0.50 |
| logit-normal | as fitted | Beta | M6 | λ | 0.94 | 0.90 | 1.44 | 1.04 |
| logit-normal | as fitted | Beta | M6 | β | 0.69 | 0.70 | 0.25 | 0.27 |
| logit-normal | high | logit-normal | M2 | k (α in M2/M4) | 0.71 | 0.73 | 0.45 | 0.46 |
| logit-normal | high | logit-normal | M3 | λ | 0.86 | 0.86 | 1.09 | 1.12 |
| logit-normal | high | logit-normal | M4 | k (α in M2/M4) | 0.89 | 0.92 | 0.63 | 0.61 |
| logit-normal | high | logit-normal | M4 | λ | 0.92 | 0.91 | 1.29 | 1.22 |
| logit-normal | high | logit-normal | M5 | k (α in M2/M4) | 0.79 | 0.81 | 0.41 | 0.39 |
| logit-normal | high | logit-normal | M5 | β | 0.64 | 0.62 | 0.32 | 0.31 |
| logit-normal | high | logit-normal | M6 | k (α in M2/M4) | 0.92 | 0.94 | 0.51 | 0.49 |
| logit-normal | high | logit-normal | M6 | λ | 0.94 | 0.94 | 1.44 | 1.48 |
| logit-normal | high | logit-normal | M6 | β | 0.69 | 0.70 | 0.25 | 0.22 |
| logit-normal | high | Beta | M2 | k (α in M2/M4) | 0.71 | 0.68 | 0.45 | 0.49 |
| logit-normal | high | Beta | M3 | λ | 0.86 | 0.80 | 1.09 | 0.75 |
| logit-normal | high | Beta | M4 | k (α in M2/M4) | 0.89 | 0.91 | 0.63 | 0.63 |
| logit-normal | high | Beta | M4 | λ | 0.92 | 0.86 | 1.29 | 0.76 |
| logit-normal | high | Beta | M5 | k (α in M2/M4) | 0.79 | 0.76 | 0.41 | 0.42 |
| logit-normal | high | Beta | M5 | β | 0.64 | 0.61 | 0.32 | 0.40 |
| logit-normal | high | Beta | M6 | k (α in M2/M4) | 0.92 | 0.93 | 0.51 | 0.50 |
| logit-normal | high | Beta | M6 | λ | 0.94 | 0.88 | 1.44 | 0.86 |
| logit-normal | high | Beta | M6 | β | 0.69 | 0.71 | 0.25 | 0.30 |
| logit-normal, rising with strength | low | logit-normal, rising | M2 | k (α in M2/M4) | 0.71 | 0.72 | 0.45 | 0.46 |
| logit-normal, rising with strength | low | logit-normal, rising | M3 | λ | 0.86 | 0.86 | 1.09 | 1.12 |
| logit-normal, rising with strength | low | logit-normal, rising | M4 | k (α in M2/M4) | 0.89 | 0.92 | 0.63 | 0.63 |
| logit-normal, rising with strength | low | logit-normal, rising | M4 | λ | 0.92 | 0.91 | 1.29 | 1.28 |
| logit-normal, rising with strength | low | logit-normal, rising | M5 | k (α in M2/M4) | 0.79 | 0.80 | 0.41 | 0.41 |
| logit-normal, rising with strength | low | logit-normal, rising | M5 | β | 0.64 | 0.64 | 0.32 | 0.32 |
| logit-normal, rising with strength | low | logit-normal, rising | M6 | k (α in M2/M4) | 0.92 | 0.93 | 0.51 | 0.50 |
| logit-normal, rising with strength | low | logit-normal, rising | M6 | λ | 0.94 | 0.93 | 1.44 | 1.43 |
| logit-normal, rising with strength | low | logit-normal, rising | M6 | β | 0.69 | 0.69 | 0.25 | 0.23 |
| logit-normal, rising with strength | low | Beta | M2 | k (α in M2/M4) | 0.71 | 0.72 | 0.45 | 0.47 |
| logit-normal, rising with strength | low | Beta | M3 | λ | 0.86 | 0.85 | 1.09 | 1.01 |
| logit-normal, rising with strength | low | Beta | M4 | k (α in M2/M4) | 0.89 | 0.92 | 0.63 | 0.64 |
| logit-normal, rising with strength | low | Beta | M4 | λ | 0.92 | 0.90 | 1.29 | 1.13 |
| logit-normal, rising with strength | low | Beta | M5 | k (α in M2/M4) | 0.79 | 0.79 | 0.41 | 0.42 |
| logit-normal, rising with strength | low | Beta | M5 | β | 0.64 | 0.64 | 0.32 | 0.35 |
| logit-normal, rising with strength | low | Beta | M6 | k (α in M2/M4) | 0.92 | 0.93 | 0.51 | 0.51 |
| logit-normal, rising with strength | low | Beta | M6 | λ | 0.94 | 0.92 | 1.44 | 1.25 |
| logit-normal, rising with strength | low | Beta | M6 | β | 0.69 | 0.70 | 0.25 | 0.28 |
| logit-normal, rising with strength | as fitted | logit-normal, rising | M2 | k (α in M2/M4) | 0.71 | 0.73 | 0.45 | 0.46 |
| logit-normal, rising with strength | as fitted | logit-normal, rising | M3 | λ | 0.86 | 0.86 | 1.09 | 1.07 |
| logit-normal, rising with strength | as fitted | logit-normal, rising | M4 | k (α in M2/M4) | 0.89 | 0.92 | 0.63 | 0.62 |
| logit-normal, rising with strength | as fitted | logit-normal, rising | M4 | λ | 0.92 | 0.91 | 1.29 | 1.28 |
| logit-normal, rising with strength | as fitted | logit-normal, rising | M5 | k (α in M2/M4) | 0.79 | 0.80 | 0.41 | 0.41 |
| logit-normal, rising with strength | as fitted | logit-normal, rising | M5 | β | 0.64 | 0.64 | 0.32 | 0.32 |
| logit-normal, rising with strength | as fitted | logit-normal, rising | M6 | k (α in M2/M4) | 0.92 | 0.93 | 0.51 | 0.50 |
| logit-normal, rising with strength | as fitted | logit-normal, rising | M6 | λ | 0.94 | 0.93 | 1.44 | 1.44 |
| logit-normal, rising with strength | as fitted | logit-normal, rising | M6 | β | 0.69 | 0.70 | 0.25 | 0.26 |
| logit-normal, rising with strength | as fitted | Beta | M2 | k (α in M2/M4) | 0.71 | 0.71 | 0.45 | 0.50 |
| logit-normal, rising with strength | as fitted | Beta | M3 | λ | 0.86 | 0.84 | 1.09 | 0.95 |
| logit-normal, rising with strength | as fitted | Beta | M4 | k (α in M2/M4) | 0.89 | 0.92 | 0.63 | 0.65 |
| logit-normal, rising with strength | as fitted | Beta | M4 | λ | 0.92 | 0.89 | 1.29 | 1.02 |
| logit-normal, rising with strength | as fitted | Beta | M5 | k (α in M2/M4) | 0.79 | 0.79 | 0.41 | 0.43 |
| logit-normal, rising with strength | as fitted | Beta | M5 | β | 0.64 | 0.65 | 0.32 | 0.38 |
| logit-normal, rising with strength | as fitted | Beta | M6 | k (α in M2/M4) | 0.92 | 0.92 | 0.51 | 0.53 |
| logit-normal, rising with strength | as fitted | Beta | M6 | λ | 0.94 | 0.91 | 1.44 | 1.13 |
| logit-normal, rising with strength | as fitted | Beta | M6 | β | 0.69 | 0.72 | 0.25 | 0.33 |
| logit-normal, rising with strength | high | logit-normal, rising | M2 | k (α in M2/M4) | 0.71 | 0.73 | 0.45 | 0.46 |
| logit-normal, rising with strength | high | logit-normal, rising | M3 | λ | 0.86 | 0.86 | 1.09 | 1.12 |
| logit-normal, rising with strength | high | logit-normal, rising | M4 | k (α in M2/M4) | 0.89 | 0.92 | 0.63 | 0.63 |
| logit-normal, rising with strength | high | logit-normal, rising | M4 | λ | 0.92 | 0.91 | 1.29 | 1.25 |
| logit-normal, rising with strength | high | logit-normal, rising | M5 | k (α in M2/M4) | 0.79 | 0.81 | 0.41 | 0.40 |
| logit-normal, rising with strength | high | logit-normal, rising | M5 | β | 0.64 | 0.64 | 0.32 | 0.29 |
| logit-normal, rising with strength | high | logit-normal, rising | M6 | k (α in M2/M4) | 0.92 | 0.94 | 0.51 | 0.49 |
| logit-normal, rising with strength | high | logit-normal, rising | M6 | λ | 0.94 | 0.93 | 1.44 | 1.45 |
| logit-normal, rising with strength | high | logit-normal, rising | M6 | β | 0.69 | 0.69 | 0.25 | 0.22 |
| logit-normal, rising with strength | high | Beta | M2 | k (α in M2/M4) | 0.71 | 0.70 | 0.45 | 0.52 |
| logit-normal, rising with strength | high | Beta | M3 | λ | 0.86 | 0.82 | 1.09 | 0.81 |
| logit-normal, rising with strength | high | Beta | M4 | k (α in M2/M4) | 0.89 | 0.92 | 0.63 | 0.68 |
| logit-normal, rising with strength | high | Beta | M4 | λ | 0.92 | 0.87 | 1.29 | 0.85 |
| logit-normal, rising with strength | high | Beta | M5 | k (α in M2/M4) | 0.79 | 0.77 | 0.41 | 0.44 |
| logit-normal, rising with strength | high | Beta | M5 | β | 0.64 | 0.69 | 0.32 | 0.43 |
| logit-normal, rising with strength | high | Beta | M6 | k (α in M2/M4) | 0.92 | 0.93 | 0.51 | 0.54 |
| logit-normal, rising with strength | high | Beta | M6 | λ | 0.94 | 0.89 | 1.44 | 0.93 |
| logit-normal, rising with strength | high | Beta | M6 | β | 0.69 | 0.72 | 0.25 | 0.35 |
| Beta, rounded, 3% random | low | Beta | M2 | k (α in M2/M4) | 0.71 | 0.72 | 0.45 | 0.46 |
| Beta, rounded, 3% random | low | Beta | M3 | λ | 0.86 | 0.83 | 1.09 | 1.13 |
| Beta, rounded, 3% random | low | Beta | M4 | k (α in M2/M4) | 0.89 | 0.93 | 0.63 | 0.61 |
| Beta, rounded, 3% random | low | Beta | M4 | λ | 0.92 | 0.89 | 1.29 | 1.25 |
| Beta, rounded, 3% random | low | Beta | M5 | k (α in M2/M4) | 0.79 | 0.80 | 0.41 | 0.40 |
| Beta, rounded, 3% random | low | Beta | M5 | β | 0.64 | 0.66 | 0.32 | 0.24 |
| Beta, rounded, 3% random | low | Beta | M6 | k (α in M2/M4) | 0.92 | 0.94 | 0.51 | 0.49 |
| Beta, rounded, 3% random | low | Beta | M6 | λ | 0.94 | 0.92 | 1.44 | 1.46 |
| Beta, rounded, 3% random | low | Beta | M6 | β | 0.69 | 0.69 | 0.25 | 0.26 |
| Beta, rounded, 3% random | as fitted | Beta | M2 | k (α in M2/M4) | 0.71 | 0.73 | 0.45 | 0.45 |
| Beta, rounded, 3% random | as fitted | Beta | M3 | λ | 0.86 | 0.84 | 1.09 | 1.22 |
| Beta, rounded, 3% random | as fitted | Beta | M4 | k (α in M2/M4) | 0.89 | 0.92 | 0.63 | 0.63 |
| Beta, rounded, 3% random | as fitted | Beta | M4 | λ | 0.92 | 0.90 | 1.29 | 1.38 |
| Beta, rounded, 3% random | as fitted | Beta | M5 | k (α in M2/M4) | 0.79 | 0.80 | 0.41 | 0.41 |
| Beta, rounded, 3% random | as fitted | Beta | M5 | β | 0.64 | 0.61 | 0.32 | 0.32 |
| Beta, rounded, 3% random | as fitted | Beta | M6 | k (α in M2/M4) | 0.92 | 0.93 | 0.51 | 0.50 |
| Beta, rounded, 3% random | as fitted | Beta | M6 | λ | 0.94 | 0.93 | 1.44 | 1.56 |
| Beta, rounded, 3% random | as fitted | Beta | M6 | β | 0.69 | 0.70 | 0.25 | 0.18 |
| Beta, rounded, 3% random | high | Beta | M2 | k (α in M2/M4) | 0.71 | 0.74 | 0.45 | 0.45 |
| Beta, rounded, 3% random | high | Beta | M3 | λ | 0.86 | 0.86 | 1.09 | 1.25 |
| Beta, rounded, 3% random | high | Beta | M4 | k (α in M2/M4) | 0.89 | 0.91 | 0.63 | 0.64 |
| Beta, rounded, 3% random | high | Beta | M4 | λ | 0.92 | 0.91 | 1.29 | 1.36 |
| Beta, rounded, 3% random | high | Beta | M5 | k (α in M2/M4) | 0.79 | 0.81 | 0.41 | 0.41 |
| Beta, rounded, 3% random | high | Beta | M5 | β | 0.64 | 0.63 | 0.32 | 0.29 |
| Beta, rounded, 3% random | high | Beta | M6 | k (α in M2/M4) | 0.92 | 0.93 | 0.51 | 0.48 |
| Beta, rounded, 3% random | high | Beta | M6 | λ | 0.94 | 0.93 | 1.44 | 1.62 |
| Beta, rounded, 3% random | high | Beta | M6 | β | 0.69 | 0.68 | 0.25 | 0.23 |
