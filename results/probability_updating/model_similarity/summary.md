# Model similarity and identifiability

Item pool: 135 items (priors × signal accuracies, both directions, plus uninformative evidence), response step 1%. Parameter sets per theory: 20 studies' fits and 10 uniform draws from the declared ranges.

## 1. Mimicry between theories

A rival *mimics* a generator at a parameter set when, refit to the generator's expected responses on the whole pool, no item gives 0.002 nats per trial or more. Classes use the share of parameter sets (fits and draws together) where that happens (≥ 80%). *Near* pairs are distinct, but the best item gives under 0.02 nats per trial at the median parameter set, so 3 nats per person take over 150 trials of that item.

0 equivalent, 8 nested, 7 near, 40 distinct of 55 pairs.

| A | B | class | B mimics A (share of sets) | A mimics B | best item A→B, median | best item B→A, median |
|---|---|---|---|---|---|---|
| bayes_noise | compression_logodds_noise | nested (bayes_noise ⊂ compression_logodds_noise) | 100% | 0% | 0.0000 | 1.0642 |
| bayes_prob_noise | linear_compression | nested (bayes_prob_noise ⊂ linear_compression) | 100% | 13% | 0.0000 | 0.1040 |
| bayes_noise | llo_bias | nested (bayes_noise ⊂ llo_bias) | 100% | 0% | 0.0000 | 1.1349 |
| bayes_prob_noise | llo_prob_noise | nested (bayes_prob_noise ⊂ llo_prob_noise) | 100% | 3% | 0.0000 | 0.9736 |
| bayes_noise | weak_strong_evidence | nested (bayes_noise ⊂ weak_strong_evidence) | 100% | 0% | 0.0000 | 1.1621 |
| llo_bias | weak_strong_evidence | nested (llo_bias ⊂ weak_strong_evidence) | 100% | 27% | 0.0000 | 0.0169 |
| bayes_sampler | bayesian_sampler | nested (bayes_sampler ⊂ bayesian_sampler) | 100% | 0% | 0.0000 | 0.2824 |
| bayes_sampler | llo_sampler | nested (bayes_sampler ⊂ llo_sampler) | 87% | 0% | 0.0000 | 1.1041 |
| bayesian_sampler | linear_compression | near | 43% | 53% | 0.0129 | 0.0011 |
| bayes_prob_noise | bayesian_sampler | near | 50% | 0% | 0.0018 | 0.4008 |
| bayes_prob_noise | bayes_sampler | near | 47% | 20% | 0.0021 | 0.0087 |
| bayes_prob_noise | llo_sampler | near | 47% | 0% | 0.0023 | 1.1745 |
| llo_prob_noise | llo_sampler | near | 47% | 30% | 0.0036 | 0.0395 |
| bayes_sampler | llo_prob_noise | near | 20% | 0% | 0.0087 | 0.9606 |
| bayes_sampler | linear_compression | near | 20% | 3% | 0.0087 | 0.1237 |

A→B is information per trial when A generates and B is refit (how well B fails to mimic A).

Partial mimicry (the rival mimics the generator in some parameter sets, below the class threshold):

- bayes_sampler mimics bayes_prob_noise at 65% of study fits and 10% of draws
- bayesian_sampler mimics bayes_prob_noise at 65% of study fits and 20% of draws
- llo_sampler mimics bayes_prob_noise at 65% of study fits and 10% of draws
- bayes_prob_noise mimics bayes_sampler at 10% of study fits and 40% of draws
- linear_compression mimics bayes_sampler at 10% of study fits and 40% of draws
- llo_prob_noise mimics bayes_sampler at 10% of study fits and 40% of draws
- compression_logodds_noise mimics bayesian_sampler at 0% of study fits and 60% of draws
- bayesian_sampler mimics compression_logodds_noise at 0% of study fits and 10% of draws
- llo_bias mimics compression_logodds_noise at 0% of study fits and 20% of draws
- weak_strong_evidence mimics compression_logodds_noise at 0% of study fits and 20% of draws
- bayes_prob_noise mimics linear_compression at 15% of study fits and 10% of draws
- bayes_sampler mimics linear_compression at 5% of study fits and 0% of draws
- bayesian_sampler mimics linear_compression at 70% of study fits and 20% of draws
- llo_prob_noise mimics linear_compression at 15% of study fits and 20% of draws
- llo_sampler mimics linear_compression at 5% of study fits and 10% of draws
- bayes_prob_noise mimics llo_prob_noise at 5% of study fits and 0% of draws
- linear_compression mimics llo_prob_noise at 5% of study fits and 0% of draws
- llo_sampler mimics llo_prob_noise at 60% of study fits and 20% of draws
- llo_prob_noise mimics llo_sampler at 10% of study fits and 70% of draws
- llo_bias mimics weak_strong_evidence at 15% of study fits and 50% of draws

## 2. Identifiability within each theory

Fisher information for one pass through the pool (one trial per item), with each parameter in units of its declared range. *SE* is the standard error along the worst-identified direction, in range units (above about 0.3 the data barely constrain it). *|r|* is the largest correlation between two parameter estimates. Medians over parameter sets.

| theory | k | worst-direction SE, fits | worst-direction SE, draws | weakest direction (fits) | largest correlation (fits) | median |r| | fits with a parameter on a bound |
|---|---|---|---|---|---|---|---|
| bayes_noise | 2 | 0.0959 | 0.132 | epsilon (20/20) | epsilon~sigma | 0.31 | 5% (epsilon 1) |
| bayes_prob_noise | 2 | 0.0797 | 0.138 | epsilon (19/20) | epsilon~tau | 0.29 | 0% |
| bayes_sampler | 3 | 0.173 | 0.625 | epsilon (6/20) | N~tau | 0.75 | 15% (N 3) |
| bayesian_sampler | 4 | 0.106 | 32.2 | epsilon (9/20) | N~tau | 0.58 | 30% (tau 4, N 2) |
| compression_logodds_noise | 3 | 0.0933 | 0.314 | epsilon (20/20) | epsilon~sigma | 0.35 | 5% (lam 1) |
| linear_compression | 3 | 0.0797 | 0.347 | epsilon (17/20) | epsilon~tau | 0.26 | 10% (lam 2) |
| llo_bias | 4 | 0.0791 | 0.134 | epsilon (20/20) | epsilon~sigma | 0.34 | 5% (beta 1, sigma 1) |
| llo_prob_noise | 4 | 0.079 | 0.243 | epsilon (18/20) | alpha~beta | 0.57 | 10% (beta 2, tau 2) |
| llo_sampler | 5 | 0.141 | 2.27 | N (7/20) | N~tau | 0.75 | 45% (N 6, tau 4, alpha 1) |
| memory_index_sampler | 4 | 0.12 | 0.504 | epsilon (9/20) | N~a | 0.79 | 35% (a 4, N 3, tau 2) |
| weak_strong_evidence | 5 | 0.12 | 0.348 | gamma (7/20) | beta~gamma | 0.87 | 25% (gamma 4, beta 2, sigma 2, alpha 1) |

## 3. Flexibility

Over 200 uniform draws from each theory's declared ranges. *Mutual information* is how many nats one response carries about the parameters on a typical item: the functional size of the model, which can differ from its parameter count. *SD of predicted mean* is the spread of the predicted mean response across draws, in probability units.

| theory | parameters | mutual information (nats/item) | max over items | SD of predicted mean |
|---|---|---|---|---|
| bayes_sampler | 3 | 0.119 | 0.136 | 0.057 |
| bayes_noise | 2 | 0.140 | 0.160 | 0.056 |
| bayes_prob_noise | 2 | 0.141 | 0.164 | 0.057 |
| memory_index_sampler | 4 | 0.146 | 0.373 | 0.066 |
| compression_logodds_noise | 3 | 0.150 | 0.178 | 0.055 |
| llo_prob_noise | 4 | 0.208 | 0.416 | 0.114 |
| linear_compression | 3 | 0.218 | 0.249 | 0.069 |
| llo_bias | 4 | 0.240 | 0.450 | 0.127 |
| weak_strong_evidence | 5 | 0.240 | 0.503 | 0.129 |
| bayesian_sampler | 4 | 0.325 | 0.469 | 0.071 |
| llo_sampler | 5 | 0.346 | 0.636 | 0.127 |
