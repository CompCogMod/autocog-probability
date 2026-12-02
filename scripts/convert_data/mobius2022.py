"""Convert Möbius, Niederle, Niehaus & Rosenblat (2022, Management Science) belief-updating data.

Raw: data/raw/mobius2022/data/main_session.csv (one row per subject, wide).

- **main** (1058 subjects): after an IQ-style quiz, each subject reports
  P(own score in the top half of quiz-takers) (`top50afterquiz` =
  `preconfidence1`), then receives 4 binary signals (`signal1..4`, 1 = "top")
  that are correct with probability 0.75, reporting a belief after each
  (`postconfidence1..4`; `preconfidence<k+1>` = `postconfidence<k>`).
- **robot** (78 subjects, the paper's "make-up" experiment): the same
  procedure, updating about a robot's performance instead of their own
  (`mupreconfidence*`, `mupostconfidence*`, `musignal*`).

Beliefs are in percent (0-100). The 0.75/0.25 likelihoods are from the
authors' analysis code (analysis_main.r). The paper's sample restrictions
(`restrict1`, `restrict2`: never updated in the wrong direction / and at
least once in the right one) are kept as flags in `extra`; no rows dropped.

Data terms: the INFORMS replication files are for verifying the paper's
results; other use needs the authors' permission (see data/README.md).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from common import RAW, bayes_posterior, to_extra, write_dataset

NAME = "mobius2022"
SRC = RAW / NAME / "data" / "main_session.csv"
ACC = 0.75
N_SIG = 4
SUBJ_COVS = ["male", "year", "top50", "top25", "quiztype", "quizright", "quizwrong",
             "quizscore", "quiztemprank", "signalsum"]

STUDIES = {
    "main": dict(pre="preconfidence", post="postconfidence", signal="signal",
                 restrict=("restrict1", "restrict2"), domain="ego",
                 item_id="own_quiz_rank",
                 item_desc="own score on an IQ-style quiz (variant `quiztype`) vs. other subjects",
                 hypothesis="own quiz score in the top half of subjects"),
    "robot": dict(pre="mupreconfidence", post="mupostconfidence", signal="musignal",
                  restrict=("murestrict1", "murestrict2"), domain="other",
                  item_id="robot_quiz_rank",
                  item_desc="a robot's quiz performance vs. subjects (make-up experiment)",
                  hypothesis="robot's quiz score in the top half"),
}


def main() -> None:
    raw = pd.read_csv(SRC)
    rows = []
    for study, cfg in STUDIES.items():
        for idx, s in raw.iterrows():
            if pd.isna(s[f"{cfg['pre']}1"]):
                continue
            sid = f"{NAME}:{study}:{int(s.subjectid)}"
            pre = [float(s[f"{cfg['pre']}{k}"]) / 100 for k in range(1, N_SIG + 1)]
            post = [float(s[f"{cfg['post']}{k}"]) / 100 for k in range(1, N_SIG + 1)]
            signals = [s[f"{cfg['signal']}{k}"] for k in range(1, N_SIG + 1)]
            chained = pre[0]
            for k, sg in enumerate(signals):
                if pd.isna(sg):  # one subject lacks round 1; the Bayesian chain breaks there
                    chained = np.nan
                    continue
                sg = int(sg)
                llr = np.log(ACC / (1 - ACC)) * (1 if sg == 1 else -1)
                chained = float(bayes_posterior(chained, llr))
                if np.isnan(pre[k]) or np.isnan(post[k]):
                    continue
                wrong = (sg == 1 and post[k] < pre[k]) or (sg == 0 and post[k] > pre[k])
                rows.append(dict(
                    dataset=NAME, study=study, source_file=f"{NAME}/data/main_session.csv",
                    source_row=f"{idx}:{study}:{k + 1}", subject_id=sid,
                    trial=k, round=k, condition="",
                    item_id=cfg["item_id"], item_desc=cfg["item_desc"], task_domain=cfg["domain"],
                    hypothesis=cfg["hypothesis"],
                    prior_reported=pre[k],
                    signal_desc="signal: top half" if sg == 1 else "signal: bottom half",
                    signal_dir=1 if sg == 1 else -1, n_signals=1,
                    p_signal_h=ACC if sg == 1 else 1 - ACC,
                    p_signal_not_h=1 - ACC if sg == 1 else ACC,
                    posterior_reported=post[k],
                    posterior_bayes=chained,
                    response_scale="percent 0-100 (integer)",
                    x_initial_prior=pre[0], x_signal=sg,
                    x_wrong_direction=bool(wrong),
                    x_boundary_prior=pre[k] in (0.0, 1.0),
                    x_paper_restrict1=None if pd.isna(s[cfg["restrict"][0]]) else int(s[cfg["restrict"][0]]),
                    x_paper_restrict2=None if pd.isna(s[cfg["restrict"][1]]) else int(s[cfg["restrict"][1]]),
                    x_paper_totalbayes=(float(s[f"totalbayes{k + 1}"]) / 100
                                        if study == "main" and pd.notna(s[f"totalbayes{k + 1}"]) else None),
                    **{f"x_{c}": s[c] for c in SUBJ_COVS},
                ))
    df = pd.DataFrame(rows)
    xcols = [c for c in df if c.startswith("x_")]
    df["extra"] = to_extra(df.rename(columns={c: c[2:] for c in xcols}), [c[2:] for c in xcols])
    df = df.drop(columns=xcols)
    write_dataset(df, NAME)


if __name__ == "__main__":
    main()
