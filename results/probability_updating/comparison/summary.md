# Probability-updating theory comparison

Score: `cv_nll_per_trial` (lower is better). Fits are pooled per study; CV holds out whole subjects. Every theory shares the same reporting stage: fitted rounding to multiples of 5 and 10, and each study's response scale.

## Ranking per study (difference from the best theory, per trial)

| study | n | winner | bayes_noise | bayes_prob_noise | bayes_sampler | bayesian_sampler | compression_logodds_noise | linear_compression | llo_bias | llo_prob_noise | llo_repeat_prior | llo_sampler | memory_index_sampler | weak_strong_evidence |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| augenblick2025/1a | 10488 | linear_compression | 0.0820 | 0.0297 | 0.0336 | 0.0029 | 0.0454 | **0** | 0.0748 | 0.0173 | 0.0316 | 0.0209 | 0.0049 | 0.0748 |
| augenblick2025/1b | 7500 | bayesian_sampler | 0.0467 | 0.0135 | 0.0143 | **0** | 0.0477 | 0.0135 | 0.0471 | 0.0146 | 0.0451 | 0.0134 | 0.0035 | 0.0254 |
| augenblick2025/2 | 8000 | llo_prob_noise | 0.1612 | 0.0555 | 0.0648 | 0.0047 | 0.0427 | 0.0007 | 0.0443 | **0** | 0.0383 | 0.0027 | 0.0596 | 0.0314 |
| buser2018/main | 5346 | llo_repeat_prior | 0.3822 | 0.4237 | 0.4050 | 0.3467 | 0.3537 | 0.3588 | 0.0217 | 0.0189 | **0** | 0.0012 | 0.0088 | 0.0217 |
| enke_graeber2023/A_beliefs | 6000 | llo_repeat_prior | 0.2819 | 0.2864 | 0.2652 | 0.1933 | 0.1747 | 0.2062 | 0.0665 | 0.1665 | **0** | 0.1064 | 0.1494 | 0.0585 |
| enke_graeber2023/A_beliefs_default | 1296 | llo_repeat_prior | 0.7179 | 0.5512 | 0.4958 | 0.3171 | 0.1840 | 0.4527 | 0.0887 | 0.2788 | **0** | 0.1691 | 0.2372 | 0.0674 |
| enke_graeber2023/B_beliefs | 5834 | llo_repeat_prior | 0.2688 | 0.1936 | 0.1883 | 0.0828 | 0.0576 | 0.1143 | 0.0581 | 0.1134 | **0** | 0.0877 | 0.1463 | 0.0331 |
| hill2017/exp1 | 11527 | llo_repeat_prior | 0.7581 | 1.1920 | 0.8656 | 0.4016 | 0.7014 | 1.1920 | 0.2986 | 0.3725 | **0** | 0.5597 | 0.4259 | 0.2986 |
| hill2017/exp2 | 3160 | llo_repeat_prior | 0.6472 | 1.0063 | 0.6945 | 0.3631 | 0.5856 | 1.0063 | 0.3320 | 0.3508 | **0** | 0.4996 | 0.4571 | 0.3188 |
| howe2022/exp1 | 602 | weak_strong_evidence | 0.1220 | 0.1881 | 0.1866 | 0.0177 | 0.0017 | 0.0516 | 0.0003 | 0.0501 | 0.0033 | 0.0269 | 0.0492 | **0** |
| howe2022/exp2 | 300 | llo_repeat_prior | 0.2188 | 0.2774 | 0.2766 | 0.0810 | 0.0430 | 0.0856 | 0.0084 | 0.0640 | **0** | 0.0389 | 0.0570 | 0.0084 |
| howe2022/exp3 | 300 | linear_compression | 0.0552 | 0.0571 | 0.0572 | 0.0000 | 0.0158 | **0** | 0.0158 | 0.0000 | 0.0169 | 0.0000 | 0.0003 | 0.0158 |
| mobius2022/main | 4230 | llo_repeat_prior | 0.9289 | 0.9592 | 0.9465 | 0.7239 | 0.7713 | 0.7396 | 0.1834 | 0.1878 | **0** | 0.1677 | 0.1896 | 0.1834 |
| mobius2022/robot | 312 | llo_repeat_prior | 0.5573 | 0.6851 | 0.6611 | 0.5404 | 0.5391 | 0.5529 | 0.2183 | 0.2940 | **0** | 0.2400 | 0.2694 | 0.2183 |
| tappin2020/S1 | 7872 | llo_sampler | 0.0337 | 0.0775 | 0.0216 | 0.0155 | 0.0183 | 0.0776 | 0.0245 | 0.0547 | 0.0116 | **0** | 0.0168 | 0.0245 |
| tappin2020/S2 | 15872 | llo_repeat_prior | 0.2568 | 0.2808 | 0.2594 | 0.2113 | 0.2063 | 0.2228 | 0.0203 | 0.0478 | **0** | 0.0096 | 0.0476 | 0.0196 |
| tappin2020/control | 8032 | llo_repeat_prior | 0.0423 | 0.0577 | 0.0243 | 0.0221 | 0.0301 | 0.0570 | 0.0365 | 0.0542 | **0** | 0.0164 | 0.0067 | 0.0365 |
| xie_hayes2022/expt1 | 1970 | memory_index_sampler | 0.1009 | 0.0213 | 0.0217 | 0.0112 | 0.0201 | 0.0150 | 0.0815 | 0.0027 | 0.0783 | 0.0029 | **0** | 0.0332 |
| xie_hayes2022/expt2 | 1784 | bayesian_sampler | 0.8562 | 0.5385 | 0.4778 | **0** | 0.1754 | 0.4983 | 0.2998 | 0.4798 | 0.2918 | 0.4337 | 0.3449 | 0.2373 |
| xie_hayes2022/expt3 | 2420 | llo_sampler | 0.1238 | 0.0420 | 0.0373 | 0.0298 | 0.0533 | 0.0361 | 0.0546 | 0.0046 | 0.0501 | **0** | 0.0216 | 0.0411 |

## Wins

- bayes_noise: 0 of 20 studies
- bayes_prob_noise: 0 of 20 studies
- bayes_sampler: 0 of 20 studies
- bayesian_sampler: 2 of 20 studies
- compression_logodds_noise: 0 of 20 studies
- linear_compression: 2 of 20 studies
- llo_bias: 0 of 20 studies
- llo_prob_noise: 1 of 20 studies
- llo_repeat_prior: 11 of 20 studies
- llo_sampler: 2 of 20 studies
- memory_index_sampler: 1 of 20 studies
- weak_strong_evidence: 1 of 20 studies

## Best theory per `noise` (minimum over `mean_rule`), difference per trial

| study | winner | logodds_gaussian | probability_gaussian | sampling |
|---|---|---|---|---|
| augenblick2025/1a | probability_gaussian | 0.0316 | **0** | 0.0029 |
| augenblick2025/1b | sampling | 0.0254 | 0.0135 | **0** |
| augenblick2025/2 | probability_gaussian | 0.0314 | **0** | 0.0027 |
| buser2018/main | logodds_gaussian | **0** | 0.0189 | 0.0012 |
| enke_graeber2023/A_beliefs | logodds_gaussian | **0** | 0.1665 | 0.1064 |
| enke_graeber2023/A_beliefs_default | logodds_gaussian | **0** | 0.2788 | 0.1691 |
| enke_graeber2023/B_beliefs | logodds_gaussian | **0** | 0.1134 | 0.0828 |
| hill2017/exp1 | logodds_gaussian | **0** | 0.3725 | 0.4016 |
| hill2017/exp2 | logodds_gaussian | **0** | 0.3508 | 0.3631 |
| howe2022/exp1 | logodds_gaussian | **0** | 0.0501 | 0.0177 |
| howe2022/exp2 | logodds_gaussian | **0** | 0.0640 | 0.0389 |
| howe2022/exp3 | probability_gaussian | 0.0158 | **0** | 0.0000 |
| mobius2022/main | logodds_gaussian | **0** | 0.1878 | 0.1677 |
| mobius2022/robot | logodds_gaussian | **0** | 0.2940 | 0.2400 |
| tappin2020/S1 | sampling | 0.0116 | 0.0547 | **0** |
| tappin2020/S2 | logodds_gaussian | **0** | 0.0478 | 0.0096 |
| tappin2020/control | logodds_gaussian | **0** | 0.0542 | 0.0067 |
| xie_hayes2022/expt1 | sampling | 0.0201 | 0.0027 | **0** |
| xie_hayes2022/expt2 | sampling | 0.1754 | 0.4798 | **0** |
| xie_hayes2022/expt3 | sampling | 0.0411 | 0.0046 | **0** |

Wins: logodds_gaussian 12, probability_gaussian 3, sampling 5
Total difference per trial summed over studies: logodds_gaussian 0.352, probability_gaussian 2.554, sampling 1.610

## Best theory per `mean_rule` (minimum over `noise`), difference per trial

| study | winner | bayes | compression | likelihood_estimation | logodds_weighting | strategy_mixture | weak_strong_weighting |
|---|---|---|---|---|---|---|---|
| augenblick2025/1a | compression | 0.0297 | **0** | 0.0049 | 0.0173 | 0.0316 | 0.0748 |
| augenblick2025/1b | compression | 0.0135 | **0** | 0.0035 | 0.0134 | 0.0451 | 0.0254 |
| augenblick2025/2 | logodds_weighting | 0.0555 | 0.0007 | 0.0596 | **0** | 0.0383 | 0.0314 |
| buser2018/main | strategy_mixture | 0.3822 | 0.3467 | 0.0088 | 0.0012 | **0** | 0.0217 |
| enke_graeber2023/A_beliefs | strategy_mixture | 0.2652 | 0.1747 | 0.1494 | 0.0665 | **0** | 0.0585 |
| enke_graeber2023/A_beliefs_default | strategy_mixture | 0.4958 | 0.1840 | 0.2372 | 0.0887 | **0** | 0.0674 |
| enke_graeber2023/B_beliefs | strategy_mixture | 0.1883 | 0.0576 | 0.1463 | 0.0581 | **0** | 0.0331 |
| hill2017/exp1 | strategy_mixture | 0.7581 | 0.4016 | 0.4259 | 0.2986 | **0** | 0.2986 |
| hill2017/exp2 | strategy_mixture | 0.6472 | 0.3631 | 0.4571 | 0.3320 | **0** | 0.3188 |
| howe2022/exp1 | weak_strong_weighting | 0.1220 | 0.0017 | 0.0492 | 0.0003 | 0.0033 | **0** |
| howe2022/exp2 | strategy_mixture | 0.2188 | 0.0430 | 0.0570 | 0.0084 | **0** | 0.0084 |
| howe2022/exp3 | compression | 0.0552 | **0** | 0.0003 | 0.0000 | 0.0169 | 0.0158 |
| mobius2022/main | strategy_mixture | 0.9289 | 0.7239 | 0.1896 | 0.1677 | **0** | 0.1834 |
| mobius2022/robot | strategy_mixture | 0.5573 | 0.5391 | 0.2694 | 0.2183 | **0** | 0.2183 |
| tappin2020/S1 | logodds_weighting | 0.0216 | 0.0155 | 0.0168 | **0** | 0.0116 | 0.0245 |
| tappin2020/S2 | strategy_mixture | 0.2568 | 0.2063 | 0.0476 | 0.0096 | **0** | 0.0196 |
| tappin2020/control | strategy_mixture | 0.0243 | 0.0221 | 0.0067 | 0.0164 | **0** | 0.0365 |
| xie_hayes2022/expt1 | likelihood_estimation | 0.0213 | 0.0112 | **0** | 0.0027 | 0.0783 | 0.0332 |
| xie_hayes2022/expt2 | compression | 0.4778 | **0** | 0.3449 | 0.2998 | 0.2918 | 0.2373 |
| xie_hayes2022/expt3 | logodds_weighting | 0.0373 | 0.0298 | 0.0216 | **0** | 0.0501 | 0.0411 |

Wins: bayes 0, compression 4, likelihood_estimation 1, logodds_weighting 3, strategy_mixture 11, weak_strong_weighting 1
Total difference per trial summed over studies: bayes 5.557, compression 3.121, likelihood_estimation 2.496, logodds_weighting 1.599, strategy_mixture 0.567, weak_strong_weighting 1.748

## Parameter estimates

### bayes_noise

| study | sigma | epsilon | round10 | round5 |
|---|---|---|---|---|
| augenblick2025/1a | 0.242 | 0.359 | 0.22 | 0.477 |
| augenblick2025/1b | 0.15 | 0.333 | 0.298 | 0.35 |
| augenblick2025/2 | 0.226 | 0.209 | 0.0564 | 0.0691 |
| buser2018/main | 0.745 | 0.0983 | 0.316 | 0.687 |
| enke_graeber2023/A_beliefs | 0.787 | 0.53 | 0.237 | 0.729 |
| enke_graeber2023/A_beliefs_default | 1.6 | 0.538 | 0.0873 | 0.474 |
| enke_graeber2023/B_beliefs | 0.916 | 0.6 | 0.434 | 0.737 |
| hill2017/exp1 | 1.23 | 0.215 | 0.188 | 0.14 |
| hill2017/exp2 | 1.23 | 0.265 | 0.231 | 0.216 |
| howe2022/exp1 | 0.579 | 0.113 | 0.0563 | 0.0073 |
| howe2022/exp2 | 0.652 | 0.0531 | 0.04 | 0 |
| howe2022/exp3 | 0.563 | 0.0447 | 0.0405 | 0 |
| mobius2022/main | 0.967 | 0.0519 | 0.201 | 0.616 |
| mobius2022/robot | 0.918 | 0.23 | 0 | 0.639 |
| tappin2020/S1 | 1.11 | 0.42 | 0.164 | 0.005 |
| tappin2020/S2 | 1.12 | 0.481 | 0.115 | 0.0446 |
| tappin2020/control | 0.521 | 0.239 | 0.142 | 0.0605 |
| xie_hayes2022/expt1 | 1.12 | 0.3 |
| xie_hayes2022/expt2 | 1.13 | 0.55 | 0 | 0.0273 |
| xie_hayes2022/expt3 | 1.26 | 0.382 |

### bayes_prob_noise

| study | tau | epsilon | round10 | round5 |
|---|---|---|---|---|
| augenblick2025/1a | 0.0618 | 0.272 | 0.207 | 0.487 |
| augenblick2025/1b | 0.0328 | 0.3 | 0.281 | 0.365 |
| augenblick2025/2 | 0.051 | 0.163 | 0.0466 | 0.0718 |
| buser2018/main | 0.142 | 0.0765 | 0.288 | 0.693 |
| enke_graeber2023/A_beliefs | 0.097 | 0.496 | 0.234 | 0.729 |
| enke_graeber2023/A_beliefs_default | 0.0489 | 0.464 | 0.109 | 0.461 |
| enke_graeber2023/B_beliefs | 0.103 | 0.501 | 0.428 | 0.739 |
| hill2017/exp1 | 0.0138 | 0.514 | 0.212 | 0.128 |
| hill2017/exp2 | 0.0142 | 0.577 | 0.256 | 0.2 |
| howe2022/exp1 | 0.121 | 0.151 | 0.0574 | 0.0063 |
| howe2022/exp2 | 0.143 | 0.0713 | 0.0408 | 0 |
| howe2022/exp3 | 0.127 | 0.0407 | 0.041 | 0 |
| mobius2022/main | 0.181 | 0.0265 | 0.183 | 0.62 |
| mobius2022/robot | 0.167 | 0.276 | 0 | 0.634 |
| tappin2020/S1 | 0.146 | 0.448 | 0.119 | 0.007 |
| tappin2020/S2 | 0.152 | 0.446 | 0.102 | 0.0423 |
| tappin2020/control | 0.0778 | 0.241 | 0.134 | 0.0585 |
| xie_hayes2022/expt1 | 0.138 | 0.238 |
| xie_hayes2022/expt2 | 0.0565 | 0.356 | 0 | 0.0174 |
| xie_hayes2022/expt3 | 0.181 | 0.244 |

### bayes_sampler

| study | N | tau | epsilon | round10 | round5 |
|---|---|---|---|---|---|
| augenblick2025/1a | 200 | 0.0527 | 0.276 | 0.207 | 0.487 |
| augenblick2025/1b | 200 | 0.0322 | 0.241 | 0.271 | 0.373 |
| augenblick2025/2 | 200 | 0.0431 | 0.153 | 0.0466 | 0.0716 |
| buser2018/main | 14 | 0.0744 | 0.0845 | 0.294 | 0.693 |
| enke_graeber2023/A_beliefs | 20.9 | 0.0243 | 0.537 | 0.239 | 0.728 |
| enke_graeber2023/A_beliefs_default | 18.5 | 0.035 | 0.404 | 0.114 | 0.459 |
| enke_graeber2023/B_beliefs | 29 | 0.0819 | 0.498 | 0.429 | 0.739 |
| hill2017/exp1 | 12 | 0.0104 | 0.272 | 0.189 | 0.152 |
| hill2017/exp2 | 8.31 | 0.0104 | 0.312 | 0.241 | 0.214 |
| howe2022/exp1 | 45.7 | 0.0982 | 0.158 | 0.0574 | 0.0063 |
| howe2022/exp2 | 48.7 | 0.128 | 0.0727 | 0.0408 | 0.0001 |
| howe2022/exp3 | 135 | 0.12 | 0.0406 | 0.041 | 0 |
| mobius2022/main | 14 | 0.14 | 0.0293 | 0.184 | 0.62 |
| mobius2022/robot | 26.8 | 0.132 | 0.292 | 0 | 0.633 |
| tappin2020/S1 | 8.43 | 0.0357 | 0.424 | 0.124 | 0.0081 |
| tappin2020/S2 | 10 | 0.0279 | 0.527 | 0.0692 | 0.0826 |
| tappin2020/control | 27.9 | 0.0148 | 0.234 | 0.136 | 0.0636 |
| xie_hayes2022/expt1 | 77.3 | 0.132 | 0.239 |
| xie_hayes2022/expt2 | 18.1 | 0.044 | 0.269 | 0 | 0.0184 |
| xie_hayes2022/expt3 | 10 | 0.136 | 0.251 |

### bayesian_sampler

| study | N | d | tau | epsilon | round10 | round5 |
|---|---|---|---|---|---|---|
| augenblick2025/1a | 200 | 0.0572 | 0.0638 | 0.219 | 0.204 | 0.489 |
| augenblick2025/1b | 50.1 | 0.0035 | 0.005 | 0.173 | 0.231 | 0.407 |
| augenblick2025/2 | 200 | 0.0567 | 0.0382 | 0.161 | 0.0476 | 0.0716 |
| buser2018/main | 14 | 0.0732 | 0.0846 | 0.0621 | 0.303 | 0.692 |
| enke_graeber2023/A_beliefs | 12.7 | 0.0851 | 0.0696 | 0.364 | 0.232 | 0.73 |
| enke_graeber2023/A_beliefs_default | 16.4 | 0.0204 | 0.0116 | 0.403 | 0.0884 | 0.507 |
| enke_graeber2023/B_beliefs | 7 | 0.0841 | 0.0539 | 0.353 | 0.44 | 0.739 |
| hill2017/exp1 | 4.3 | 0.0094 | 0.005 | 0.312 | 0.163 | 0.0868 |
| hill2017/exp2 | 9.77 | 0.0096 | 0.005 | 0.316 | 0 | 0.363 |
| howe2022/exp1 | 21 | 0.157 | 0.101 | 0.0567 | 0.0581 | 0.0057 |
| howe2022/exp2 | 39 | 0.191 | 0.114 | 0.021 | 0.0413 | 0.0001 |
| howe2022/exp3 | 165 | 0.153 | 0.118 | 0.0331 | 0.041 | 0 |
| mobius2022/main | 8 | 0.16 | 0.104 | 0.0113 | 0.188 | 0.62 |
| mobius2022/robot | 7.79 | 0.153 | 0.123 | 0.119 | 0 | 0.634 |
| tappin2020/S1 | 10.3 | 0.0074 | 0.0249 | 0.448 | 0.0939 | 0.0534 |
| tappin2020/S2 | 6 | 0.101 | 0.104 | 0.274 | 0.106 | 0.042 |
| tappin2020/control | 24.5 | 0.0071 | 0.0159 | 0.218 | 0.141 | 0.065 |
| xie_hayes2022/expt1 | 9.26 | 0.0487 | 0.0981 | 0.199 |
| xie_hayes2022/expt2 | 25 | 0.0165 | 0.005 | 0.408 | 0 | 0.151 |
| xie_hayes2022/expt3 | 6.78 | 0.0418 | 0.117 | 0.223 |

### compression_logodds_noise

| study | lam | sigma | epsilon | round10 | round5 |
|---|---|---|---|---|---|
| augenblick2025/1a | 0.942 | 0.297 | 0.286 | 0.211 | 0.487 |
| augenblick2025/1b | 0.985 | 0.246 | 0.243 | 0.274 | 0.371 |
| augenblick2025/2 | 0.898 | 0.217 | 0.175 | 0.0468 | 0.075 |
| buser2018/main | 0.953 | 0.71 | 0.0726 | 0.346 | 0.692 |
| enke_graeber2023/A_beliefs | 0.924 | 0.886 | 0.331 | 0.238 | 0.729 |
| enke_graeber2023/A_beliefs_default | 0.944 | 1.1 | 0.213 | 0.115 | 0.473 |
| enke_graeber2023/B_beliefs | 0.859 | 0.938 | 0.275 | 0.458 | 0.734 |
| hill2017/exp1 | 0.993 | 1.03 | 0.23 | 0.193 | 0.145 |
| hill2017/exp2 | 0.992 | 1.06 | 0.271 | 0.236 | 0.222 |
| howe2022/exp1 | 0.728 | 0.545 | 0.0509 | 0.0569 | 0.0067 |
| howe2022/exp2 | 0.659 | 0.554 | 0.0206 | 0.0401 | 0 |
| howe2022/exp3 | 0.732 | 0.532 | 0.0471 | 0.0408 | 0 |
| mobius2022/main | 0.807 | 0.809 | 0.0131 | 0.222 | 0.61 |
| mobius2022/robot | 0.893 | 0.914 | 0.129 | 0 | 0.641 |
| tappin2020/S1 | 0.995 | 1.13 | 0.391 | 0.167 | 0.0074 |
| tappin2020/S2 | 0.931 | 1.16 | 0.268 | 0.143 | 0.0481 |
| tappin2020/control | 0.995 | 0.527 | 0.225 | 0.144 | 0.062 |
| xie_hayes2022/expt1 | 0.894 | 1.22 | 0.102 |
| xie_hayes2022/expt2 | 0.935 | 1.03 | 0.16 | 0 | 0.0214 |
| xie_hayes2022/expt3 | 0.932 | 1.28 | 0.193 |

### linear_compression

| study | lam | tau | epsilon | round10 | round5 |
|---|---|---|---|---|---|
| augenblick2025/1a | 0.886 | 0.0686 | 0.221 | 0.205 | 0.489 |
| augenblick2025/1b | 0.99 | 0.0346 | 0.289 | 0.278 | 0.367 |
| augenblick2025/2 | 0.882 | 0.0473 | 0.162 | 0.0476 | 0.0716 |
| buser2018/main | 0.814 | 0.132 | 0.0553 | 0.295 | 0.693 |
| enke_graeber2023/A_beliefs | 0.794 | 0.104 | 0.377 | 0.233 | 0.73 |
| enke_graeber2023/A_beliefs_default | 0.939 | 0.0351 | 0.459 | 0.126 | 0.456 |
| enke_graeber2023/B_beliefs | 0.822 | 0.0988 | 0.403 | 0.433 | 0.739 |
| hill2017/exp1 | 1 | 0.0138 | 0.514 | 0.212 | 0.128 |
| hill2017/exp2 | 1 | 0.0142 | 0.577 | 0.256 | 0.2 |
| howe2022/exp1 | 0.69 | 0.117 | 0.0611 | 0.0582 | 0.0057 |
| howe2022/exp2 | 0.619 | 0.123 | 0.0213 | 0.0413 | 0 |
| howe2022/exp3 | 0.694 | 0.121 | 0.0332 | 0.041 | 0 |
| mobius2022/main | 0.64 | 0.143 | 0.0126 | 0.186 | 0.62 |
| mobius2022/robot | 0.657 | 0.157 | 0.119 | 0 | 0.634 |
| tappin2020/S1 | 0.987 | 0.147 | 0.444 | 0.119 | 0.007 |
| tappin2020/S2 | 0.743 | 0.162 | 0.279 | 0.103 | 0.0423 |
| tappin2020/control | 0.983 | 0.0784 | 0.236 | 0.134 | 0.0585 |
| xie_hayes2022/expt1 | 0.93 | 0.14 | 0.21 |
| xie_hayes2022/expt2 | 0.949 | 0.0518 | 0.356 | 0 | 0.0172 |
| xie_hayes2022/expt3 | 0.912 | 0.178 | 0.213 |

### llo_bias

| study | alpha | beta | sigma | epsilon | round10 | round5 |
|---|---|---|---|---|---|---|
| augenblick2025/1a | 2.11 | 0.939 | 0.255 | 0.339 | 0.215 | 0.481 |
| augenblick2025/1b | 0.998 | 0.989 | 0.157 | 0.326 | 0.296 | 0.351 |
| augenblick2025/2 | 0.81 | 0.711 | 0.229 | 0.161 | 0.0513 | 0.0708 |
| buser2018/main | 1.01 | 0.3 | 0.339 | 0.159 | 0.314 | 0.686 |
| enke_graeber2023/A_beliefs | 0.858 | 0.366 | 0.667 | 0.323 | 0.236 | 0.729 |
| enke_graeber2023/A_beliefs_default | 0.884 | 0.154 | 0.804 | 0.233 | 0.109 | 0.474 |
| enke_graeber2023/B_beliefs | 0.509 | 0.45 | 1.03 | 0.222 | 0.439 | 0.739 |
| hill2017/exp1 | 1 | 0.0048 | 0.05 | 0.428 | 0.147 | 0.109 |
| hill2017/exp2 | 1.04 | 0.0946 | 0.212 | 0.434 | 0.222 | 0.231 |
| howe2022/exp1 | 0.723 | 0.694 | 0.544 | 0.0512 | 0.0569 | 0.0067 |
| howe2022/exp2 | 0.74 | 0.465 | 0.533 | 0.0247 | 0.0406 | 0 |
| howe2022/exp3 | 0.904 | 0.721 | 0.532 | 0.0471 | 0.0408 | 0 |
| mobius2022/main | 0.974 | 0.174 | 0.265 | 0.147 | 0.194 | 0.619 |
| mobius2022/robot | 1.02 | 0.314 | 0.533 | 0.169 | 0 | 0.639 |
| tappin2020/S1 | 1 | 0.56 | 0.899 | 0.454 | 0.163 | 0.0027 |
| tappin2020/S2 | 0.945 | 0.16 | 0.723 | 0.286 | 0.124 | 0.0391 |
| tappin2020/control | 0.944 | 0.51 | 0.522 | 0.229 | 0.142 | 0.0606 |
| xie_hayes2022/expt1 | 0.736 | 0.674 | 1.3 | 0.134 |
| xie_hayes2022/expt2 | 0.828 | 0.295 | 1.2 | 0.165 | 0 | 0.0261 |
| xie_hayes2022/expt3 | 0.865 | 0.328 | 1.21 | 0.215 |

### llo_prob_noise

| study | alpha | beta | tau | epsilon | round10 | round5 |
|---|---|---|---|---|---|---|
| augenblick2025/1a | 2.11 | 0.878 | 0.0665 | 0.241 | 0.205 | 0.488 |
| augenblick2025/1b | 0.998 | 0.999 | 0.0328 | 0.299 | 0.281 | 0.365 |
| augenblick2025/2 | 0.828 | 0.713 | 0.0471 | 0.163 | 0.048 | 0.071 |
| buser2018/main | 0.995 | 0.284 | 0.0627 | 0.149 | 0.307 | 0.69 |
| enke_graeber2023/A_beliefs | 0.79 | 0.433 | 0.0925 | 0.383 | 0.234 | 0.73 |
| enke_graeber2023/A_beliefs_default | 1 | 0.125 | 0.0227 | 0.437 | 0.152 | 0.44 |
| enke_graeber2023/B_beliefs | 0.368 | 0.703 | 0.102 | 0.406 | 0.429 | 0.739 |
| hill2017/exp1 | 1 | 0.0012 | 0.005 | 0.422 | 0.143 | 0.0659 |
| hill2017/exp2 | 1 | 0.0009 | 0.005 | 0.492 | 0.181 | 0.147 |
| howe2022/exp1 | 2.63 | 0.656 | 0.117 | 0.0614 | 0.0582 | 0.0057 |
| howe2022/exp2 | 0.701 | 0.442 | 0.119 | 0.024 | 0.0414 | 0 |
| howe2022/exp3 | 2.11 | 0.683 | 0.121 | 0.0332 | 0.041 | 0 |
| mobius2022/main | 0.965 | 0.167 | 0.0514 | 0.136 | 0.19 | 0.62 |
| mobius2022/robot | 0.943 | 0.267 | 0.0869 | 0.208 | 0 | 0.635 |
| tappin2020/S1 | 1.06 | 0.397 | 0.105 | 0.493 | 0.128 | 0.0069 |
| tappin2020/S2 | 0.909 | 0.14 | 0.105 | 0.304 | 0.105 | 0.0422 |
| tappin2020/control | 0.941 | 1.76 | 0.0792 | 0.233 | 0.134 | 0.0585 |
| xie_hayes2022/expt1 | 1.04 | 0.732 | 0.133 | 0.234 |
| xie_hayes2022/expt2 | 1.29 | 0.675 | 0.0428 | 0.391 | 0 | 0.0179 |
| xie_hayes2022/expt3 | 0.851 | 0.474 | 0.153 | 0.237 |

### llo_repeat_prior

| study | alpha | beta | sigma | rho | epsilon | round10 | round5 |
|---|---|---|---|---|---|---|---|
| augenblick2025/1a | 2.22 | 0.961 | 0.22 | 0.102 | 0.326 | 0.167 | 0.475 |
| augenblick2025/1b | 0.998 | 0.99 | 0.153 | 0.0182 | 0.32 | 0.299 | 0.343 |
| augenblick2025/2 | 0.804 | 0.741 | 0.233 | 0.0372 | 0.156 | 0.0529 | 0.0702 |
| buser2018/main | 1.01 | 0.353 | 0.363 | 0.121 | 0.151 | 0.292 | 0.669 |
| enke_graeber2023/A_beliefs | 0.775 | 0.487 | 0.678 | 0.203 | 0.304 | 0.155 | 0.722 |
| enke_graeber2023/A_beliefs_default | 0.769 | 0.242 | 1.03 | 0.23 | 0.178 | 0.0534 | 0.43 |
| enke_graeber2023/B_beliefs | 0.449 | 0.505 | 1.04 | 0.143 | 0.198 | 0.362 | 0.739 |
| hill2017/exp1 | 0.0016 | 1.45 | 2.88 | 0.552 | 0 | 0.137 | 0.0417 |
| hill2017/exp2 | 0 | 1.4 | 2.86 | 0.477 | 0 | 0.176 | 0.112 |
| howe2022/exp1 | 1.39 | 0.7 | 0.542 | 0.0082 | 0.052 | 0.0493 | 0.0068 |
| howe2022/exp2 | 0.733 | 0.485 | 0.538 | 0.0306 | 0.0242 | 0.0221 | 0 |
| howe2022/exp3 | 1.31 | 0.738 | 0.535 | 0.0201 | 0.0467 | 0.0221 | 0 |
| mobius2022/main | 0.939 | 0.33 | 0.376 | 0.349 | 0.0868 | 0.144 | 0.521 |
| mobius2022/robot | 1.04 | 0.475 | 0.56 | 0.295 | 0.178 | 0.0137 | 0.544 |
| tappin2020/S1 | 0.994 | 0.679 | 1.01 | 0.0627 | 0.434 | 0.155 | 0.0021 |
| tappin2020/S2 | 0.934 | 0.182 | 0.78 | 0.0666 | 0.271 | 0.111 | 0.0354 |
| tappin2020/control | 0.931 | 1.33 | 0.592 | 0.108 | 0.209 | 0.121 | 0.0492 |
| xie_hayes2022/expt1 | 0.697 | 0.725 | 1.35 | 0.0399 | 0.113 |
| xie_hayes2022/expt2 | 0.818 | 0.295 | 1.23 | 0.0293 | 0.16 | 0 | 0.0177 |
| xie_hayes2022/expt3 | 0.835 | 0.337 | 1.33 | 0.0622 | 0.19 |

### llo_sampler

| study | alpha | beta | N | tau | epsilon | round10 | round5 |
|---|---|---|---|---|---|---|---|
| augenblick2025/1a | 1.51 | 0.879 | 200 | 0.0584 | 0.243 | 0.205 | 0.488 |
| augenblick2025/1b | 0.997 | 0.982 | 200 | 0.0324 | 0.239 | 0.271 | 0.373 |
| augenblick2025/2 | 0.823 | 0.71 | 200 | 0.0345 | 0.159 | 0.0482 | 0.0709 |
| buser2018/main | 0.993 | 0.29 | 54.5 | 0.0273 | 0.144 | 0.312 | 0.691 |
| enke_graeber2023/A_beliefs | 0.822 | 0.391 | 24.4 | 0.014 | 0.385 | 0.235 | 0.73 |
| enke_graeber2023/A_beliefs_default | 0.964 | 0.125 | 87.2 | 0.005 | 0.39 | 0.118 | 0.463 |
| enke_graeber2023/B_beliefs | 0.487 | 0.522 | 12 | 0.0356 | 0.324 | 0.434 | 0.738 |
| hill2017/exp1 | 1.04 | 0.0983 | 200 | 0.005 | 0.358 | 0.186 | 0.143 |
| hill2017/exp2 | 1.05 | 0.0842 | 200 | 0.005 | 0.428 | 0.226 | 0.223 |
| howe2022/exp1 | 3 | 0.661 | 18.9 | 0.0216 | 0.0641 | 0.0549 | 0.0123 |
| howe2022/exp2 | 0.702 | 0.439 | 25.4 | 0.0761 | 0.0202 | 0.0412 | 0.0001 |
| howe2022/exp3 | 2.97 | 0.683 | 187 | 0.116 | 0.0331 | 0.041 | 0 |
| mobius2022/main | 0.961 | 0.176 | 69 | 0.0053 | 0.128 | 0.189 | 0.621 |
| mobius2022/robot | 0.962 | 0.28 | 29.7 | 0.0111 | 0.206 | 0.0001 | 0.637 |
| tappin2020/S1 | 0.954 | 0.589 | 8.47 | 0.0351 | 0.402 | 0.125 | 0.0084 |
| tappin2020/S2 | 0.837 | 0.168 | 10.2 | 0.028 | 0.218 | 0.0537 | 0.097 |
| tappin2020/control | 0.922 | 2.42 | 27.8 | 0.0146 | 0.223 | 0.137 | 0.0639 |
| xie_hayes2022/expt1 | 1.04 | 0.73 | 200 | 0.13 | 0.234 |
| xie_hayes2022/expt2 | 1.15 | 0.304 | 31.2 | 0.0244 | 0.335 | 0 | 0.0223 |
| xie_hayes2022/expt3 | 0.799 | 0.469 | 9.4 | 0.0921 | 0.226 |

### memory_index_sampler

| study | N | a | tau | epsilon | round10 | round5 |
|---|---|---|---|---|---|---|
| augenblick2025/1a | 92 | 3.02 | 0.0565 | 0.216 | 0.204 | 0.489 |
| augenblick2025/1b | 84 | 0.525 | 0.0264 | 0.196 | 0.272 | 0.369 |
| augenblick2025/2 | 100 | 5 | 0.0404 | 0.147 | 0.0467 | 0.0716 |
| buser2018/main | 7.58 | 4.21 | 0.044 | 0.148 | 0.311 | 0.691 |
| enke_graeber2023/A_beliefs | 10.7 | 1.15 | 0.0197 | 0.448 | 0.249 | 0.725 |
| enke_graeber2023/A_beliefs_default | 4.43 | 2.5 | 0.0125 | 0.426 | 0.154 | 0.443 |
| enke_graeber2023/B_beliefs | 14 | 0.642 | 0.0733 | 0.417 | 0.434 | 0.738 |
| hill2017/exp1 | 2.03 | 2.82 | 0.005 | 0.365 | 0.159 | 0.102 |
| hill2017/exp2 | 4 | 4.23 | 0.0051 | 0.435 | 0.229 | 0.197 |
| howe2022/exp1 | 25 | 2.77 | 0.0954 | 0.0621 | 0.058 | 0.0059 |
| howe2022/exp2 | 5.69 | 1.2 | 0.0216 | 0.0663 | 0.0204 | 0.0064 |
| howe2022/exp3 | 25.1 | 2.89 | 0.1 | 0.0317 | 0.041 | 0.0001 |
| mobius2022/main | 4.56 | 5 | 0.0418 | 0.135 | 0.191 | 0.62 |
| mobius2022/robot | 4.5 | 1.53 | 0.0194 | 0.223 | 0 | 0.636 |
| tappin2020/S1 | 8 | 0.1 | 0.0463 | 0.389 | 0.128 | 0.0058 |
| tappin2020/S2 | 2.26 | 2.48 | 0.0921 | 0.32 | 0.106 | 0.0421 |
| tappin2020/control | 14.2 | 0.211 | 0.0105 | 0.183 | 0.13 | 0.0597 |
| xie_hayes2022/expt1 | 56 | 4.74 | 0.129 | 0.23 |
| xie_hayes2022/expt2 | 10 | 0.238 | 0.0313 | 0.247 | 0.0001 | 0.0143 |
| xie_hayes2022/expt3 | 12.3 | 0.1 | 0.148 | 0.199 |

### weak_strong_evidence

| study | alpha | beta | gamma | sigma | epsilon | round10 | round5 |
|---|---|---|---|---|---|---|---|
| augenblick2025/1a | 3 | 0.951 | 0.974 | 0.256 | 0.339 | 0.214 | 0.482 |
| augenblick2025/1b | 0.982 | 1.04 | 0.772 | 0.272 | 0.208 | 0.269 | 0.375 |
| augenblick2025/2 | 0.829 | 0.482 | 0.618 | 0.226 | 0.159 | 0.052 | 0.0699 |
| buser2018/main | 1.01 | 0.287 | 0.732 | 0.339 | 0.159 | 0.314 | 0.686 |
| enke_graeber2023/A_beliefs | 0.855 | 0.478 | 0.646 | 0.666 | 0.313 | 0.236 | 0.729 |
| enke_graeber2023/A_beliefs_default | 0.865 | 0.412 | 0.442 | 0.75 | 0.241 | 0.111 | 0.473 |
| enke_graeber2023/B_beliefs | 0.434 | 0.765 | 0.655 | 0.965 | 0.229 | 0.445 | 0.74 |
| hill2017/exp1 | 1 | 0.0052 | 0.101 | 0.05 | 0.428 | 0.147 | 0.109 |
| hill2017/exp2 | 1 | 0.0046 | 0.1 | 0.05 | 0.503 | 0.182 | 0.194 |
| howe2022/exp1 | 1.51 | 0.678 | 1.37 | 0.54 | 0.0531 | 0.0568 | 0.0067 |
| howe2022/exp2 | 0.748 | 0.47 | 1.1 | 0.533 | 0.0247 | 0.0406 | 0 |
| howe2022/exp3 | 1.51 | 0.711 | 0.972 | 0.532 | 0.0471 | 0.0408 | 0 |
| mobius2022/main | 0.974 | 0.17 | 1.28 | 0.265 | 0.147 | 0.194 | 0.619 |
| mobius2022/robot | 1.02 | 0.307 | 1.25 | 0.533 | 0.169 | 0 | 0.639 |
| tappin2020/S1 | 1 | 0.672 | 1.5 | 0.899 | 0.454 | 0.163 | 0.0027 |
| tappin2020/S2 | 0.951 | 0.198 | 0.561 | 0.723 | 0.286 | 0.124 | 0.0392 |
| tappin2020/control | 0.944 | 2.42 | 0.318 | 0.522 | 0.229 | 0.142 | 0.0606 |
| xie_hayes2022/expt1 | 0.594 | 0.855 | 0.1 | 1.24 | 0.115 |
| xie_hayes2022/expt2 | 0.698 | 1.12 | 0.432 | 1.09 | 0.168 | 0 | 0.0256 |
| xie_hayes2022/expt3 | 0.799 | 0.662 | 0.687 | 1.22 | 0.192 |

