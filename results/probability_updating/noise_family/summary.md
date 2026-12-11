# Which response-noise family fits people's repeated answers?

Held-out repeat test (`scripts/noise_family_repeats.py`). In each study, a cell is one person shown the same prior and evidence more than once. The cell's mean answer is free (integrated over a population distribution estimated without a shape), so no updating model is assumed. Every family has the same answer process around it: exact copies of the previous answer to the cell, heaping on 1, 5 or 10 points (answers scored as the interval they were rounded to), and lapses. Families are fitted to 4 of 5 folds of people and score the held-out people's answers, each predicted from the other answers in its cell. Differences are in log score summed over held-out answers, with a paired SE over people; positive means better than the best of the three named families.

Exponent a: the variance of an answer is about [mu(1-mu)]^a. Probability-scale normal is a = 0, Beta a = 1, logit-normal a = 2. c: the SD is multiplied by exp(c S), S = |log LR|.

## Held-out scores

| study | people | answers | family | log score per answer | difference from best named (SE) |
|---|---|---|---|---|---|
| Augenblick 1a | 414 | 1345 | probnorm | -2.934 | -1.0 (5.2) |
| Augenblick 1a | 414 | 1345 | beta | -2.933 | +0.0 (0.0) |
| Augenblick 1a | 414 | 1345 | logitnorm | -2.945 | -15.8 (8.8) |
| Augenblick 1a | 414 | 1345 | general | -2.948 | -20.4 (8.3) |
| Augenblick 1a | 414 | 1345 | general+S | -2.903 | +40.5 (26.3) |
| Augenblick 1b | 443 | 1598 | probnorm | -2.474 | -48.2 (14.6) |
| Augenblick 1b | 443 | 1598 | beta | -2.450 | -10.2 (7.3) |
| Augenblick 1b | 443 | 1598 | logitnorm | -2.443 | +0.0 (0.0) |
| Augenblick 1b | 443 | 1598 | general | -2.443 | +0.1 (2.1) |
| Augenblick 1b | 443 | 1598 | general+S | -2.461 | -28.5 (34.9) |
| Enke & Graeber A | 500 | 4333 | probnorm | -2.857 | -105.0 (30.0) |
| Enke & Graeber A | 500 | 4333 | beta | -2.846 | -59.5 (23.7) |
| Enke & Graeber A | 500 | 4333 | logitnorm | -2.833 | +0.0 (0.0) |
| Enke & Graeber A | 500 | 4333 | general | -2.832 | +3.2 (12.8) |
| Enke & Graeber A | 500 | 4333 | general+S | -2.835 | -11.0 (22.9) |
| Enke & Graeber B | 505 | 1211 | probnorm | -2.900 | +0.0 (0.0) |
| Enke & Graeber B | 505 | 1211 | beta | -2.921 | -24.8 (12.9) |
| Enke & Graeber B | 505 | 1211 | logitnorm | -2.904 | -4.9 (17.5) |
| Enke & Graeber B | 505 | 1211 | general | -2.884 | +19.7 (14.0) |
| Enke & Graeber B | 505 | 1211 | general+S | -2.849 | +62.0 (17.7) |
| Xie & Hayes 3 (11-point slider) | 200 | 496 | probnorm | -1.253 | -0.3 (0.5) |
| Xie & Hayes 3 (11-point slider) | 200 | 496 | beta | -1.253 | +0.0 (0.0) |
| Xie & Hayes 3 (11-point slider) | 200 | 496 | logitnorm | -1.253 | -0.2 (0.5) |
| Xie & Hayes 3 (11-point slider) | 200 | 496 | general | -1.240 | +6.3 (4.8) |
| Xie & Hayes 3 (11-point slider) | 200 | 496 | general+S | -1.344 | -45.2 (10.4) |

## Fitted to all people

| study | family | a | c | SD at 50% | copy | lapse | heaped 1 / 5 / 10 |
|---|---|---|---|---|---|---|---|
| Augenblick 1a | probnorm | 0.00 | 0.00 | 0.073 | 0.30 | 0.136 | 0.30 / 0.38 / 0.33 |
| Augenblick 1a | beta | 1.00 | 0.00 | 0.075 | 0.30 | 0.139 | 0.30 / 0.37 / 0.33 |
| Augenblick 1a | logitnorm | 2.00 | 0.00 | 0.085 | 0.31 | 0.131 | 0.30 / 0.37 / 0.33 |
| Augenblick 1a | general | 1.47 | 0.00 | 0.080 | 0.30 | 0.135 | 0.30 / 0.37 / 0.33 |
| Augenblick 1a | general+S | 4.00 | 0.44 | 0.082 | 0.32 | 0.069 | 0.33 / 0.36 / 0.31 |
| Augenblick 1b | probnorm | 0.00 | 0.00 | 0.060 | 0.44 | 0.084 | 0.41 / 0.32 / 0.27 |
| Augenblick 1b | beta | 1.00 | 0.00 | 0.069 | 0.44 | 0.078 | 0.41 / 0.32 / 0.27 |
| Augenblick 1b | logitnorm | 2.00 | 0.00 | 0.082 | 0.44 | 0.073 | 0.42 / 0.31 / 0.27 |
| Augenblick 1b | general | 1.88 | 0.00 | 0.080 | 0.44 | 0.073 | 0.41 / 0.31 / 0.27 |
| Augenblick 1b | general+S | 3.36 | 0.83 | 0.072 | 0.45 | 0.015 | 0.44 / 0.29 / 0.27 |
| Enke & Graeber A | probnorm | 0.00 | 0.00 | 0.128 | 0.26 | 0.085 | 0.14 / 0.61 / 0.25 |
| Enke & Graeber A | beta | 1.00 | 0.00 | 0.128 | 0.26 | 0.084 | 0.14 / 0.61 / 0.25 |
| Enke & Graeber A | logitnorm | 2.00 | 0.00 | 0.145 | 0.25 | 0.072 | 0.15 / 0.60 / 0.25 |
| Enke & Graeber A | general | 2.46 | 0.00 | 0.157 | 0.25 | 0.066 | 0.16 / 0.60 / 0.24 |
| Enke & Graeber A | general+S | 2.55 | 0.14 | 0.138 | 0.25 | 0.058 | 0.16 / 0.59 / 0.24 |
| Enke & Graeber B | probnorm | 0.00 | 0.00 | 0.234 | 0.23 | 0.004 | 0.11 / 0.41 / 0.48 |
| Enke & Graeber B | beta | 1.00 | 0.00 | 0.196 | 0.22 | 0.126 | 0.00 / 0.46 / 0.54 |
| Enke & Graeber B | logitnorm | 2.00 | 0.00 | 0.188 | 0.20 | 0.116 | 0.02 / 0.45 / 0.54 |
| Enke & Graeber B | general | 5.00 | 0.00 | 0.245 | 0.19 | 0.043 | 0.07 / 0.42 / 0.51 |
| Enke & Graeber B | general+S | 5.00 | 0.20 | 0.191 | 0.19 | 0.000 | 0.11 / 0.40 / 0.49 |
| Xie & Hayes 3 (11-point slider) | probnorm | 0.00 | 0.00 | 0.026 | 0.00 | 0.095 | fixed 10 |
| Xie & Hayes 3 (11-point slider) | beta | 1.00 | 0.00 | 0.025 | 0.00 | 0.096 | fixed 10 |
| Xie & Hayes 3 (11-point slider) | logitnorm | 2.00 | 0.00 | 0.025 | 0.00 | 0.096 | fixed 10 |
| Xie & Hayes 3 (11-point slider) | general | -1.00 | 0.00 | 0.024 | 0.00 | 0.083 | fixed 10 |
| Xie & Hayes 3 (11-point slider) | general+S | 3.98 | 0.35 | 0.023 | 0.23 | 0.132 | fixed 10 |

## Simulation check

Answers simulated from each named family's fit to that study (same people, cells and strengths), then put through the same test. Correct means the test's best named family is the one that generated the answers.

| study | generated by | best named family | runner-up's deficit (SE) | general: a | general+S: c |
|---|---|---|---|---|---|
| Augenblick 1a | beta | logitnorm | 1.9 (5.7) | -1.00 | 0.09 |
| Augenblick 1a | logitnorm | logitnorm | 3.3 (5.7) | 2.67 | 0.13 |
| Augenblick 1a | probnorm | probnorm | 5.9 (5.7) | -1.00 | -0.02 |
| Augenblick 1b | beta | beta | 9.8 (9.2) | 1.25 | -0.01 |
| Augenblick 1b | logitnorm | logitnorm | 2.6 (8.8) | 1.77 | -0.04 |
| Augenblick 1b | probnorm | probnorm | 17.7 (8.9) | -0.18 | 0.02 |
| Enke & Graeber A | beta | beta | 23.9 (17.7) | 1.49 | 0.01 |
| Enke & Graeber A | logitnorm | logitnorm | 46.1 (19.6) | 2.23 | -0.01 |
| Enke & Graeber A | probnorm | probnorm | 29.6 (10.1) | 0.28 | -0.02 |
| Enke & Graeber B | beta | probnorm | 6.7 (5.8) | 5.00 | -0.03 |
| Enke & Graeber B | logitnorm | logitnorm | 2.3 (6.2) | 2.73 | 0.01 |
| Enke & Graeber B | probnorm | probnorm | 0.1 (4.2) | 2.15 | 0.02 |
| Xie & Hayes 3 (11-point slider) | beta | probnorm | 0.0 (0.4) | 0.25 | 0.03 |
| Xie & Hayes 3 (11-point slider) | logitnorm | probnorm | 1.7 (0.6) | -1.00 | -0.02 |
| Xie & Hayes 3 (11-point slider) | probnorm | probnorm | 0.5 (0.5) | -0.56 | 0.01 |
