# mobius2022 — Möbius, Niederle, Niehaus & Rosenblat (2022), "Managing Self-Confidence: Theory and Experimental Evidence", Management Science

Converter: `scripts/convert_data/mobius2022.py`.

Raw files:
- `data/raw/mobius2022/data/main_session.csv`: one wide row per subject, documented in `main_session_codebook.xlsx`.
- `code/analysis_main.r`: the authors' analysis code. We only read it; we never ran it.

**Terms of use.** The INFORMS replication files may be used only to verify the paper's results; any other use needs permission from all authors. Ask them before publishing analyses of this data or committing derived data publicly.

## Design
- **main** (1058 subjects):
  - Subjects take an IQ-style quiz; there are 9 quiz variants, given in `quiztype`.
  - They then report P(own score in the top half) (`top50afterquiz` = `preconfidence1`).
  - They receive 4 binary signals (`signal1..4`, 1 = "top"), each correct with probability 0.75, and report a belief after each (`postconfidence1..4`).
  - Beliefs are in percent (0–100) and converted to 0–1 here.
- **robot** (78 subjects): the paper's "make-up" experiment. The procedure is the same, but subjects update about a robot's performance instead of their own (`mu*` variables). The paper uses it as a non-ego control.
- **Signal accuracy 0.75.** The authors' Bayes benchmark in `analysis_main.r` uses 0.75/0.25. Our chained Bayesian posterior matches the data's `totalbayes1..4` to within 1e-7.
- `competition_session.csv` (the second follow-up, on competitive behaviour) has no belief updating and is not converted.

## Rows and columns
- **Rows:** one per posterior. main: 1058 × 4 − 2 = 4230 rows. One subject has no round-1 signal or round-1/2 beliefs; those rows are skipped, and the chained Bayesian posterior is NaN from that point on. robot: 78 × 4 = 312 rows.
- **Indexing:** `round` = `trial` = signal index (0–3).
- **Priors:**
  - `prior_reported` is the belief just before the signal.
  - `prior_objective` is NaN, because there is no given base rate.
- **Bayesian posteriors:**
  - `posterior_bayes` is chained from the subject's initial belief, as in `totalbayes`.
  - `posterior_bayes_rep_prior` is a one-step update from the belief reported just before.
- **`extra`:**
  - per round: initial_prior, signal, wrong_direction, boundary_prior;
  - the paper's flags: paper_restrict1 (never updated in the wrong direction) and paper_restrict2 (that, plus at least one update in the right direction);
  - paper_totalbayes (main only);
  - subject covariates: male, year, top50 and top25 (beliefs before the quiz), quiztype, quizright, quizwrong, quizscore, quiztemprank (percentile among same-variant takers), signalsum.

## Exclusions (none applied)
The paper's restrictions are kept as flags. 75% of main subjects and 60% of robot subjects pass `restrict1`.

## Sanity
Excluding priors at 0 or 1:

| | after a good signal | Bayes | after a bad signal | Bayes | wrong-direction updates | no update |
|---|---|---|---|---|---|---|
| main | +0.063 | +0.21 | −0.037 | −0.19 | 9% | 37% |
| robot | +0.067 | +0.20 | −0.032 | −0.19 | 17% | 28% |

Updating is strongly conservative in both studies, with a good-news/bad-news asymmetry in main. The mean initial belief is 0.42 in main.

## Caveats
- Whether a subject is actually in the top half is not in the file; `quiztemprank` gives the rank among subjects who took the same variant up to that time.
- Responses are integer percent.
- There are no response times.
