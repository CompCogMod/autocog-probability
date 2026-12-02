"""Convert Loibl & Leuders (2025, JEP:LMC) "Bayesian reasoning without numbers" data.

Raw: data/raw/loibl2025/study{1,2,3}_data_proportions in Bayesian reasoning final.csv
(semicolon-separated, one row per subject, wide) plus the codebook.

Design (codebook; Loibl & Leuders, CogSci 2024, which reports studies 1-2):
- Each subject judges 8 (study 1) or 6 (studies 2-3) Bayesian cases shown only as
  bar charts, with no numbers. Prior bars and the likelihood bars are displayed,
  and the subject sets a posterior bar (0..1).
- Framing is between subjects: Condition 1 = proportions ("a large part of..."),
  Condition 2 = single-event probabilities. Responses are in `Task Proportion k`
  or `Task Probability k` accordingly.
- Study 1: 37 maths teacher-education students; the cases ask which of two
  misconceptions (shorter-is-larger, SL, vs. whole-number, WN) a student with
  an erroneous answer has.
- Study 2: 61 11th graders; the cases are about flu and a positive test.
- Study 3: university students (semester recorded); the cases are flu and
  positive tests, judging from the subjects' strategy descriptions.
- The authors' strategy classification (BUS = Bayesian, APES = averaging,
  ENS = evidence-neglect, PNS = prior-neglect) and its Bayes factor are kept
  in `extra`.

**Missing inputs.** The prior and likelihood values behind each case's bars are
not in the data, the codebook or the CogSci paper. `TASK_PARAMS` below is
therefore empty: rows carry the reported posterior but no prior or likelihoods,
so `load_trials` (which needs a log LR) skips them. Fill `TASK_PARAMS` with
(prior, P(D|H), P(D|not-H)) per (study, task) from the authors or the JEP:LMC
paper and rerun to make the data fittable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from common import RAW, to_extra, write_dataset

NAME = "loibl2025"
FILES = {s: f"study{s}_data_proportions in Bayesian reasoning final.csv" for s in (1, 2, 3)}
N_TASKS = {1: 8, 2: 6, 3: 6}
CONDITIONS = {"1": "proportion", "2": "probability"}
CONTEXT = {
    1: ("other", "student with an erroneous answer: which misconception (SL vs. WN)",
        "case k of 8: a student's erroneous answer to a decimal-comparison item; bars show the "
        "base rates of the two misconceptions and the error rate under each (values not published)"),
    2: ("other", "patient with a positive test has the flu",
        "case k of 6: flu prevalence and positive-test rates shown as bars (values not published)"),
    3: ("other", "patient with a positive test has the flu",
        "case k of 6: flu prevalence and positive-test rates shown as bars (values not published)"),
}
# (study, task) -> (prior P(H), P(D|H), P(D|not-H)); unknown so far, see module docstring.
TASK_PARAMS: dict[tuple[int, int], tuple[float, float, float]] = {}
SUBJ_COVS = {"Age": "age", "Sex": "sex", "Semester": "semester",
             "Self-reported skills in proportions": "skill_proportions",
             "Self-reported skills in probabilities": "skill_probabilities",
             "Classification strategy": "strategy_class",
             "Classification strategy, only BF >3": "strategy_class_bf3"}


def _num(x) -> float:
    if pd.isna(x) or str(x).strip().strip("_") == "":  # '___' marks a missing response
        return np.nan
    return float(str(x).replace(",", "."))


def main() -> None:
    rows = []
    for study, fname in FILES.items():
        raw = pd.read_csv(RAW / NAME / fname, sep=";", encoding="utf-8-sig", dtype=str)
        rating_col = next(c for c in raw.columns if c.startswith("Rating Strategy"))
        domain, hypothesis, desc = CONTEXT[study]
        for idx, s in raw.iterrows():
            cond = CONDITIONS[str(s["Condition"]).strip()]
            col = "Task Proportion" if cond == "proportion" else "Task Probability"
            for k in range(1, N_TASKS[study] + 1):
                post = _num(s.get(f"{col} {k}"))
                if np.isnan(post):
                    continue
                prior, p_h, p_not_h = TASK_PARAMS.get((study, k), (np.nan, np.nan, np.nan))
                rows.append(dict(
                    dataset=NAME, study=f"study{study}", source_file=f"{NAME}/{fname}",
                    source_row=f"{idx}:{k}", subject_id=f"{NAME}:study{study}:{s['Code'].strip()}",
                    trial=k - 1, round=0, condition=cond,
                    item_id=f"study{study}_task{k}", item_desc=desc.replace("case k", f"case {k}"),
                    task_domain=domain, hypothesis=hypothesis,
                    prior_objective=prior, p_signal_h=p_h, p_signal_not_h=p_not_h, n_signals=1,
                    signal_desc="positive test / erroneous answer, shown as bars without numbers",
                    signal_dir=1 if study in (2, 3) else np.nan,
                    posterior_reported=post,
                    response_scale="adjustable posterior bar 0-1 (graphical, no numbers)",
                    x_framing=cond,
                    x_strategy_rating_verbal=s.get(rating_col),
                    x_language_rating=s.get("Rating Language"),
                    x_strategy_bf=_num(s.get("BF")),
                    **{f"x_{v}": s.get(c) for c, v in SUBJ_COVS.items()},
                ))
    df = pd.DataFrame(rows)
    xcols = [c for c in df if c.startswith("x_")]
    df["extra"] = to_extra(df.rename(columns={c: c[2:] for c in xcols}), [c[2:] for c in xcols])
    df = df.drop(columns=xcols)
    write_dataset(df, NAME)


if __name__ == "__main__":
    main()
