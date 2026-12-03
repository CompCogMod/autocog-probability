# Item and test information

Expected log-likelihood ratio per person (nats) for a test of 60 trials, response step 1%. Each ordered pair is generator vs rival, with the rival refit to the generator's expected responses on that design; values are means over 20 studies' fitted parameters for the generator. 3 nats is about a BIC gap of 6 before the parameter penalty.

6 of 110 ordered pairs are left out of the statistics below: the rival mimics the generator on every item in the pool (under 0.002 nats per trial), because the generator is nested in it. Only the BIC penalty can favour the simpler model there.

Items were chosen for the worst over studies' parameters (each pair counted at the study where it is least separated).

## Test information by design

The worst-study columns take, for each pair, the study whose fitted parameters separate it least, leaving out (pair, study) cells where the rival mimics the generator on every item.

| design | smallest pair | 10th pct pair | median pair | pairs ≥ 3 nats | median worst study | worst study ≥ 3 nats |
|---|---|---|---|---|---|---|
| assembled test | 0.20 | 2.63 | 15.20 | 91/104 | 3.14 | 53/104 |
| assembled test without estimation block | 0.19 | 2.65 | 15.60 | 90/104 | 3.32 | 53/104 |
| whole grid, evenly | 0.34 | 1.90 | 10.37 | 88/104 | 1.68 | 38/104 |
| enke_graeber2023/A_beliefs items | 0.39 | 1.64 | 8.70 | 88/104 | 1.38 | 28/104 |
| augenblick2025/1b items | 0.14 | 1.17 | 4.46 | 72/104 | 0.33 | 1/104 |
| tappin2020/S2 items | 0.01 | 1.63 | 8.73 | 87/104 | 1.08 | 24/104 |
| mobius2022/main items | 0.00 | 1.51 | 6.17 | 78/104 | 0.59 | 8/104 |
| xie_hayes2022/expt3 items | 0.16 | 1.91 | 9.07 | 88/104 | 1.42 | 24/104 |

## Assembled test

Estimation block: 20 trials chosen to estimate weak_strong_evidence (D-optimal); the rest chosen for model discrimination.

| item | prior | log LR | Bayes | trials | of which estimation block |
|---|---|---|---|---|---|
| p0.05_llr-4.60 | 0.05 | -4.60 | 0.001 | 6 |  |
| p0.05_llr-0.20 | 0.05 | -0.20 | 0.041 | 1 |  |
| p0.05_llr+2.94 | 0.05 | +2.94 | 0.500 | 2 |  |
| p0.05_llr+4.60 | 0.05 | +4.60 | 0.839 | 4 |  |
| p0.1_llr-4.60 | 0.1 | -4.60 | 0.001 | 1 | 1 |
| p0.1_llr+1.39 | 0.1 | +1.39 | 0.308 | 1 | 1 |
| p0.1_llr+4.60 | 0.1 | +4.60 | 0.917 | 3 | 3 |
| p0.35_llr-4.60 | 0.35 | -4.60 | 0.005 | 4 |  |
| p0.35_llr-2.20 | 0.35 | -2.20 | 0.056 | 2 | 1 |
| p0.35_llr+4.60 | 0.35 | +4.60 | 0.982 | 2 |  |
| p0.5_llr-4.60 | 0.5 | -4.60 | 0.010 | 4 |  |
| p0.5_llr+4.60 | 0.5 | +4.60 | 0.990 | 1 | 1 |
| p0.65_llr-4.60 | 0.65 | -4.60 | 0.018 | 3 | 1 |
| p0.65_llr+2.20 | 0.65 | +2.20 | 0.944 | 5 |  |
| p0.8_llr+1.39 | 0.8 | +1.39 | 0.941 | 1 | 1 |
| p0.9_llr-4.60 | 0.9 | -4.60 | 0.083 | 1 | 1 |
| p0.9_llr-0.85 | 0.9 | -0.85 | 0.794 | 1 | 1 |
| p0.9_llr-0.20 | 0.9 | -0.20 | 0.880 | 1 | 1 |
| p0.9_llr+2.20 | 0.9 | +2.20 | 0.988 | 1 | 1 |
| p0.95_llr-4.60 | 0.95 | -4.60 | 0.161 | 3 |  |
| p0.95_llr-1.39 | 0.95 | -1.39 | 0.826 | 1 | 1 |
| p0.95_llr-0.85 | 0.95 | -0.85 | 0.891 | 2 | 2 |
| p0.95_llr+0.85 | 0.95 | +0.85 | 0.978 | 3 | 3 |
| p0.95_llr+1.39 | 0.95 | +1.39 | 0.987 | 1 | 1 |
| p0.95_llr+4.60 | 0.95 | +4.60 | 0.999 | 6 |  |

## Hardest pairs for the assembled test

| generator | rival | nats per person (mean over studies) | trials to reach 3 nats | worst study | nats there |
|---|---|---|---|---|---|
| bayes_prob_noise | llo_sampler | 0.20 | 889 | augenblick2025/1a | 0.06 |
| bayes_sampler | bayesian_sampler | 0.42 | 431 | enke_graeber2023/A_beliefs | 0.00 |
| bayes_prob_noise | bayes_sampler | 0.65 | 275 | augenblick2025/1a | 0.06 |
| bayes_prob_noise | bayesian_sampler | 0.69 | 259 | howe2022/exp1 | 0.01 |
| linear_compression | bayesian_sampler | 0.70 | 258 | xie_hayes2022/expt2 | 0.09 |
| llo_prob_noise | llo_sampler | 1.20 | 150 | augenblick2025/1a | 0.03 |
| bayes_sampler | llo_sampler | 1.44 | 125 | enke_graeber2023/A_beliefs_default | 0.00 |
| llo_sampler | llo_prob_noise | 1.98 | 91 | augenblick2025/1a | 0.06 |
| weak_strong_evidence | llo_bias | 2.38 | 76 | augenblick2025/1a | 0.04 |
| bayes_sampler | llo_prob_noise | 2.57 | 70 | augenblick2025/1a | 0.09 |
| bayes_sampler | linear_compression | 2.63 | 68 | augenblick2025/1a | 0.09 |
| bayes_sampler | bayes_prob_noise | 2.63 | 68 | augenblick2025/1a | 0.09 |
| linear_compression | llo_prob_noise | 2.85 | 63 | tappin2020/control | 0.07 |
| linear_compression | llo_sampler | 3.14 | 57 | tappin2020/control | 0.11 |
| bayes_prob_noise | memory_index_sampler | 3.66 | 49 | xie_hayes2022/expt3 | 0.13 |

## Most informative single items (summed over pairs, per trial)

| item | summed information | smallest pair | hardest pair |
|---|---|---|---|
| p0.8_llr-4.60 | 39.62 | 0.0012 | bayes_prob_noise vs llo_sampler |
| p0.2_llr+4.60 | 39.62 | 0.0012 | bayes_prob_noise vs llo_sampler |
| p0.9_llr-4.60 | 39.45 | 0.0032 | bayes_prob_noise vs llo_sampler |
| p0.1_llr+4.60 | 39.45 | 0.0032 | bayes_prob_noise vs llo_sampler |
| p0.95_llr-4.60 | 39.38 | 0.0061 | bayes_prob_noise vs llo_sampler |
| p0.05_llr+4.60 | 39.38 | 0.0061 | bayes_prob_noise vs llo_sampler |
| p0.65_llr-4.60 | 38.31 | 0.0011 | bayes_prob_noise vs llo_sampler |
| p0.35_llr+4.60 | 38.31 | 0.0011 | bayes_prob_noise vs llo_sampler |
| p0.5_llr-4.60 | 37.35 | 0.0015 | bayes_prob_noise vs llo_sampler |
| p0.5_llr+4.60 | 37.35 | 0.0015 | bayes_prob_noise vs llo_sampler |
| p0.35_llr-4.60 | 35.06 | 0.0020 | bayes_prob_noise vs llo_sampler |
| p0.65_llr+4.60 | 35.06 | 0.0020 | bayes_prob_noise vs llo_sampler |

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
| bayes_noise | sigma | 0.198 | 0.199 | 0.917 |
| bayes_noise | epsilon | 0.0686 | 0.0683 | 0.283 |
| bayes_prob_noise | tau | 0.0205 | 0.0208 | 0.112 |
| bayes_prob_noise | epsilon | 0.0702 | 0.0705 | 0.274 |
| bayes_sampler | N | 17.1 | 17.6 | 23.9 |
| bayes_sampler | tau | 0.0166 | 0.0166 | 0.0483 |
| bayes_sampler | epsilon | 0.0687 | 0.0684 | 0.26 |
| bayesian_sampler | N | 266 | 272 | 46.8 |
| bayesian_sampler | b | 26.3 | 27 | 7.97 |
| bayesian_sampler | tau | 0.0168 | 0.0165 | 0.095 |
| bayesian_sampler | epsilon | 0.0665 | 0.0663 | 0.218 |
| compression_logodds_noise | lam | 0.0193 | 0.0192 | 0.932 |
| compression_logodds_noise | sigma | 0.133 | 0.133 | 0.9 |
| compression_logodds_noise | epsilon | 0.069 | 0.0684 | 0.203 |
| linear_compression | lam | 0.0374 | 0.0371 | 0.884 |
| linear_compression | tau | 0.0132 | 0.0133 | 0.111 |
| linear_compression | epsilon | 0.0702 | 0.0705 | 0.229 |
| llo_bias | alpha | 0.0432 | 0.0428 | 0.924 |
| llo_bias | beta | 0.025 | 0.0246 | 0.408 |
| llo_bias | sigma | 0.0758 | 0.0757 | 0.533 |
| llo_bias | epsilon | 0.0681 | 0.0681 | 0.219 |
| llo_prob_noise | alpha | 0.0869 | 0.0842 | 0.997 |
| llo_prob_noise | beta | 0.0475 | 0.0508 | 0.458 |
| llo_prob_noise | tau | 0.0133 | 0.0133 | 0.0831 |
| llo_prob_noise | epsilon | 0.0685 | 0.0688 | 0.239 |
| llo_sampler | alpha | 0.0788 | 0.0804 | 0.963 |
| llo_sampler | beta | 0.0401 | 0.0394 | 0.454 |
| llo_sampler | N | 17.6 | 18 | 42.8 |
| llo_sampler | tau | 0.0166 | 0.0163 | 0.0277 |
| llo_sampler | epsilon | 0.0681 | 0.0681 | 0.23 |
| memory_index_sampler | N | 7.23 | 7.97 | 10.3 |
| memory_index_sampler | a | 0.384 | 0.367 | 2.49 |
| memory_index_sampler | tau | 0.00757 | 0.00745 | 0.0411 |
| memory_index_sampler | epsilon | 0.0662 | 0.066 | 0.219 |
| weak_strong_evidence | alpha | 0.0568 | 0.0582 | 0.962 |
| weak_strong_evidence | beta | 0.158 | 0.171 | 0.572 |
| weak_strong_evidence | gamma | 0.279 | 0.316 | 0.671 |
| weak_strong_evidence | sigma | 0.0835 | 0.0853 | 0.533 |
| weak_strong_evidence | epsilon | 0.066 | 0.0663 | 0.2 |
