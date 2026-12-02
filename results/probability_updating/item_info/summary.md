# Item and test information

Expected log-likelihood ratio per person (nats) for a test of 60 trials, response step 1%. Each ordered pair is generator vs rival, with the rival refit to the generator's expected responses on that design; values are means over 20 studies' fitted parameters for the generator. 3 nats is about a BIC gap of 6 before the parameter penalty.

6 of 110 ordered pairs are left out of the statistics below: the rival mimics the generator on every item in the pool (under 0.002 nats per trial), because the generator is nested in it. Only the BIC penalty can favour the simpler model there.

## Test information by design

| design | smallest pair | 10th pct pair | median pair | pairs ≥ 3 nats |
|---|---|---|---|---|
| assembled test | 0.38 | 3.45 | 22.64 | 96/104 |
| assembled test without estimation block | 0.38 | 3.68 | 24.49 | 97/104 |
| whole grid, evenly | 0.34 | 1.90 | 10.37 | 88/104 |
| enke_graeber2023/A_beliefs items | 0.39 | 1.64 | 8.70 | 88/104 |
| augenblick2025/1b items | 0.14 | 1.17 | 4.46 | 72/104 |
| tappin2020/S2 items | 0.01 | 1.63 | 8.73 | 87/104 |
| mobius2022/main items | 0.00 | 1.51 | 6.17 | 78/104 |
| xie_hayes2022/expt3 items | 0.16 | 1.91 | 9.07 | 88/104 |

## Assembled test

Estimation block: 20 trials chosen to estimate weak_strong_evidence (D-optimal); the rest chosen for model discrimination.

| item | prior | log LR | Bayes | trials | of which estimation block |
|---|---|---|---|---|---|
| p0.05_llr-4.60 | 0.05 | -4.60 | 0.001 | 6 |  |
| p0.1_llr-4.60 | 0.1 | -4.60 | 0.001 | 6 | 1 |
| p0.1_llr+1.39 | 0.1 | +1.39 | 0.308 | 1 | 1 |
| p0.1_llr+4.60 | 0.1 | +4.60 | 0.917 | 3 | 3 |
| p0.35_llr-2.20 | 0.35 | -2.20 | 0.056 | 1 | 1 |
| p0.35_llr+4.60 | 0.35 | +4.60 | 0.982 | 6 |  |
| p0.5_llr-4.60 | 0.5 | -4.60 | 0.010 | 6 |  |
| p0.5_llr+4.60 | 0.5 | +4.60 | 0.990 | 6 | 1 |
| p0.65_llr-4.60 | 0.65 | -4.60 | 0.018 | 1 | 1 |
| p0.8_llr+1.39 | 0.8 | +1.39 | 0.941 | 1 | 1 |
| p0.9_llr-4.60 | 0.9 | -4.60 | 0.083 | 1 | 1 |
| p0.9_llr-0.85 | 0.9 | -0.85 | 0.794 | 1 | 1 |
| p0.9_llr-0.20 | 0.9 | -0.20 | 0.880 | 1 | 1 |
| p0.9_llr+2.20 | 0.9 | +2.20 | 0.988 | 1 | 1 |
| p0.9_llr+4.60 | 0.9 | +4.60 | 0.999 | 6 |  |
| p0.95_llr-1.39 | 0.95 | -1.39 | 0.826 | 1 | 1 |
| p0.95_llr-0.85 | 0.95 | -0.85 | 0.891 | 2 | 2 |
| p0.95_llr+0.85 | 0.95 | +0.85 | 0.978 | 3 | 3 |
| p0.95_llr+1.39 | 0.95 | +1.39 | 0.987 | 1 | 1 |
| p0.95_llr+4.60 | 0.95 | +4.60 | 0.999 | 6 |  |

## Hardest pairs for the assembled test

| generator | rival | nats per person | trials to reach 3 nats |
|---|---|---|---|
| bayes_prob_noise | llo_sampler | 0.38 | 471 |
| bayes_sampler | bayesian_sampler | 0.44 | 406 |
| bayes_prob_noise | bayes_sampler | 0.63 | 288 |
| bayes_prob_noise | bayesian_sampler | 1.04 | 173 |
| linear_compression | bayesian_sampler | 1.08 | 167 |
| llo_prob_noise | llo_sampler | 1.49 | 121 |
| bayes_sampler | llo_sampler | 1.87 | 96 |
| llo_sampler | llo_prob_noise | 2.47 | 73 |
| bayes_prob_noise | memory_index_sampler | 3.28 | 55 |
| bayes_sampler | memory_index_sampler | 3.34 | 54 |
| weak_strong_evidence | llo_bias | 3.37 | 53 |
| bayes_sampler | llo_prob_noise | 3.62 | 50 |
| bayes_sampler | bayes_prob_noise | 3.67 | 49 |
| bayes_sampler | linear_compression | 3.67 | 49 |
| linear_compression | llo_prob_noise | 5.50 | 33 |

## Most informative single items (summed over pairs, per trial)

| item | summed information | smallest pair | hardest pair |
|---|---|---|---|
| p0.05_llr-4.60 | 45.75 | 0.0064 | bayes_sampler vs bayesian_sampler |
| p0.95_llr+4.60 | 45.75 | 0.0064 | bayes_sampler vs bayesian_sampler |
| p0.1_llr-4.60 | 43.50 | 0.0064 | bayes_sampler vs bayesian_sampler |
| p0.9_llr+4.60 | 43.50 | 0.0064 | bayes_sampler vs bayesian_sampler |
| p0.8_llr+4.60 | 41.30 | 0.0064 | bayes_sampler vs bayesian_sampler |
| p0.2_llr-4.60 | 41.30 | 0.0064 | bayes_sampler vs bayesian_sampler |
| p0.5_llr-4.60 | 40.90 | 0.0055 | bayes_prob_noise vs llo_sampler |
| p0.5_llr+4.60 | 40.90 | 0.0055 | bayes_prob_noise vs llo_sampler |
| p0.65_llr-4.60 | 40.85 | 0.0037 | bayes_prob_noise vs llo_sampler |
| p0.35_llr+4.60 | 40.85 | 0.0037 | bayes_prob_noise vs llo_sampler |
| p0.35_llr-4.60 | 40.44 | 0.0064 | bayes_sampler vs bayesian_sampler |
| p0.65_llr+4.60 | 40.44 | 0.0064 | bayes_sampler vs bayesian_sampler |

## Pairs only the BIC penalty can separate (rival mimics generator)

- bayes_noise inside compression_logodds_noise
- bayes_noise inside llo_bias
- bayes_noise inside weak_strong_evidence
- bayes_prob_noise inside linear_compression
- bayes_prob_noise inside llo_prob_noise
- llo_bias inside weak_strong_evidence

## Parameter standard errors for one person doing the assembled test

Median over studies' fitted parameters; rounding rates held fixed.

| theory | parameter | SE | SE without estimation block | typical fitted value |
|---|---|---|---|---|
| bayes_noise | sigma | 0.225 | 0.248 | 0.917 |
| bayes_noise | epsilon | 0.0642 | 0.0635 | 0.283 |
| bayes_prob_noise | tau | 0.0221 | 0.0234 | 0.112 |
| bayes_prob_noise | epsilon | 0.0691 | 0.0689 | 0.274 |
| bayes_sampler | N | 24.5 | 62.4 | 23.9 |
| bayes_sampler | tau | 0.014 | 0.0146 | 0.0483 |
| bayes_sampler | epsilon | 0.0661 | 0.0645 | 0.26 |
| bayesian_sampler | N | 380 | 1.28e+03 | 46.8 |
| bayesian_sampler | b | 37.4 | 117 | 7.97 |
| bayesian_sampler | tau | 0.0152 | 0.0183 | 0.095 |
| bayesian_sampler | epsilon | 0.0644 | 0.0631 | 0.218 |
| compression_logodds_noise | lam | 0.016 | 0.015 | 0.932 |
| compression_logodds_noise | sigma | 0.133 | 0.133 | 0.9 |
| compression_logodds_noise | epsilon | 0.0641 | 0.0624 | 0.203 |
| linear_compression | lam | 0.035 | 0.0338 | 0.884 |
| linear_compression | tau | 0.014 | 0.0145 | 0.111 |
| linear_compression | epsilon | 0.0691 | 0.069 | 0.229 |
| llo_bias | alpha | 0.0501 | 0.075 | 0.924 |
| llo_bias | beta | 0.0245 | 0.0278 | 0.408 |
| llo_bias | sigma | 0.0812 | 0.0823 | 0.533 |
| llo_bias | epsilon | 0.0643 | 0.0643 | 0.219 |
| llo_prob_noise | alpha | 0.108 | 0.269 | 0.997 |
| llo_prob_noise | beta | 0.0517 | 0.0687 | 0.458 |
| llo_prob_noise | tau | 0.0141 | 0.0141 | 0.0831 |
| llo_prob_noise | epsilon | 0.068 | 0.0679 | 0.239 |
| llo_sampler | alpha | 0.0943 | 0.2 | 0.963 |
| llo_sampler | beta | 0.0379 | 0.0479 | 0.454 |
| llo_sampler | N | 19.6 | 24 | 42.8 |
| llo_sampler | tau | 0.0157 | 0.0167 | 0.0277 |
| llo_sampler | epsilon | 0.0673 | 0.0678 | 0.23 |
| memory_index_sampler | N | 7.85 | 8.49 | 10.3 |
| memory_index_sampler | a | 0.461 | 0.459 | 2.49 |
| memory_index_sampler | tau | 0.00786 | 0.00744 | 0.0411 |
| memory_index_sampler | epsilon | 0.0642 | 0.0638 | 0.219 |
| weak_strong_evidence | alpha | 0.068 | 0.0943 | 0.962 |
| weak_strong_evidence | beta | 0.203 | 317 | 0.572 |
| weak_strong_evidence | gamma | 0.344 | 711 | 0.671 |
| weak_strong_evidence | sigma | 0.0974 | 0.0998 | 0.533 |
| weak_strong_evidence | epsilon | 0.0659 | 0.0679 | 0.2 |
