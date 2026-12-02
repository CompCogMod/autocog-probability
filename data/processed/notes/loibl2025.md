# loibl2025 — Loibl & Leuders (2025), "Bayesian reasoning without numbers: Are proportions more natural than probabilities?", JEP:LMC

Converter: `scripts/convert_data/loibl2025.py`. Raw files are in `data/raw/loibl2025/`:
- `study{1,2,3}_data_proportions in Bayesian reasoning final.csv`: semicolon-separated, one row per subject;
- the codebook;
- `LoiblLeuders data info.txt`.

Studies 1 and 2 are also described in Loibl & Leuders (2024), CogSci proceedings ([escholarship.org/uc/item/4p61c93w](https://escholarship.org/uc/item/4p61c93w)).

## Design
- **Task.** Bayesian cases shown only as bar charts, with no numbers:
  - a prior bar, plus two bars giving the likelihoods (hit rates);
  - movable auxiliary lines to help the subject;
  - an adjustable posterior bar, which is the response, recorded on 0–1.
- **Framing (between subjects):** Condition 1 is proportions ("a large part of …"); Condition 2 is single-event probabilities.
- **Studies:**
  - **Study 1:** 37 maths teacher-education students; 8 cases about which of two misconceptions (shorter-is-larger, SL, vs. whole-number, WN) a student with an erroneous answer has.
  - **Study 2:** 61 11th graders; 6 cases about flu and a positive test.
  - **Study 3:** 94 university students (semester recorded); 6 cases. The context is flu and positive tests, judging from the subjects' strategy descriptions.
- **Case values were chosen to tell strategies apart.** The values were picked so that the posteriors implied by the Bayesian update strategy (BUS), averaging prior and evidence (APES), evidence-only (EOS/ENS) and prior-only (POS/PNS) strategies differ as much as possible.

## Rows and columns
- **Rows:** one per case judgement, 1214 in total; a few responses are missing (coded `___` or blank).
- **Indexing:**
  - `item_id` = `study<s>_task<k>`;
  - `trial` = k − 1 (the cases were shown in a fixed sequence);
  - `round` = 0.
- `condition` is proportion or probability.
- **`extra`:**
  - the framing;
  - the authors' strategy classifications: verbal rating, language rating, the Bayesian classification and its Bayes factor, and the classification counted only when BF > 3;
  - age, sex, semester, and self-rated skill with proportions and with probabilities.
- The German free-text strategy descriptions are not copied.

## Missing inputs: not fittable yet
The prior and likelihood values behind each case's bars are not in the data, the codebook or the CogSci paper.

As a result:
- `prior_objective`, `p_signal_*`, `log_lr` and `posterior_bayes` are NaN;
- `load_trials` and the theory comparison skip these rows.

To make the data usable, get the (prior, P(D|H), P(D|not-H)) values per study and case from the authors or the JEP:LMC paper, enter them in `TASK_PARAMS` in the converter, and rerun it.

## Sanity
| Study | Mean posterior, proportion framing | Mean posterior, probability framing |
|---|---|---|
| 1 | 0.51 | 0.49 |
| 2 | 0.55 | 0.60 |
| 3 | 0.61 | 0.64 |

## Caveats
- **The study 1 hypothesis is unclear.** We infer it from the paper; which misconception the posterior bar refers to needs checking against the paper.
- **The direction of the evidence is unknown for study 1,** so `signal_dir` is NaN there.
- **Studies 2 and 3** are coded +1, since a positive test favours flu.
