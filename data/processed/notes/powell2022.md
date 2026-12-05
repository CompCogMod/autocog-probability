# powell2022 — Powell (2022), CogSci, "A descriptive Bayesian account of optimism in belief revision"

Converter: `scripts/convert_data/powell2022.py` → `data/processed/powell2022.csv.gz` (3,720 rows: 186 people × 20 life events).
Source: `data/life-events-large-2021-12-14.csv` from the paper's public repository
(https://github.com/derekpowell/bayesian-optimism-cogsci22, MIT licence), copied to `data/raw/powell2022/`. evid-reasoning has
a full methods card (`docs/data-cards/powell2022.md`) and its own harmonizer (`code/harmonize_powell2022.R`); this converter
follows the paper's own model instead (below).

**Licence:** MIT, so it is in the committed `all_datasets.csv.gz`. Qualtrics response ids, dates and demographics are dropped.

## Design
- **Events.** 20 life events, 10 negative (items 1–10) and 10 positive (11–20), each with a true base rate from 1% to 82%
  (the same for everyone).
- **Per event.** The participant types their own chance of the event and the average person's chance (order counterbalanced,
  not recorded), is told the true base rate, and types their own chance again. All answers are typed whole numbers 0–100.
- **Sample.** 197 recruited; the 186 who pass the attention check (`check_77` = 77) are kept, as in the paper.

## Column derivation
- **Prior.** `prior_reported` = own chance before (`_P1`). `prior_objective` is NaN: nobody states a prior for the person's own risk.
- **Evidence.** `log_lr` = logit(true base rate) − logit(reported average chance, `_B1`), the paper's eq. 4 (Rmd L114–117).
  `_B1` is clipped to 0.5–99.5% for this, as the paper does. `p_signal_*` are NaN: no likelihoods exist, only their ratio.
- **Posterior.** `posterior_reported` = own chance after (`_S2`).
- **Trial order.** Not in the file. `trial` is the event number (0–19), so odd/even splits alternate events.
- **`extra` fields:** `true_base_rate`, `reported_average_chance`, `event_negative`, `good_news` (the paper's coding: the true
  rate is better for the person than they thought), `lot_r_optimism` (LOT-R, 0–24; items 1, 4, 10 plus reversed 3, 7, 9).

## Flags
- **The evidence is partly a report.** The likelihood ratio rests on the person's own reported average chance, so it carries
  that report's noise and rounding. A conservative-looking β here partly reflects noise in the evidence (errors-in-variables
  attenuation), not only underweighting. evid-reasoning models the reported average as a noisy reading of an unobserved
  belief instead (its decision of 2026-12-02); that model is not reproduced here.
- **Repeating the prior is common:** 37% of answers equal the prior report.
- **Self-relevant, valenced events.** Unlike every other dataset here, the hypothesis is about the participant's own future,
  and good versus bad news is the paper's question (optimism).
- **Overlapping events** (die before 70 / before 80; live past 90 / past 100; earn over $75k / over $100k; two cancer items).
