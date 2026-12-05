"""Convert Powell (2022, CogSci): updating beliefs about one's own life events.

Design (one study, 197 MTurk workers, 186 after the attention check): for each of 20
life events (10 negative, 10 positive), the participant types (a) their own chance of
the event and (b) the average person's chance, in counterbalanced order; is then told
the true base rate; and (c) types their own chance again. All numbers are typed 0-100.

Mapping, as in the paper's own model (eq. 4; Rmd L104-117 of
https://github.com/derekpowell/bayesian-optimism-cogsci22):
  - prior_reported = own chance before (column suffix _P1);
  - posterior_reported = own chance after (_S2);
  - log_lr = logit(true base rate) - logit(reported average person's chance, _B1). The
    evidence is the true rate set against what the person thought the average was; it is
    not set by the experimenter alone, so it carries the noise of the _B1 report.
    Reports of exactly 0 and 100 in _B1 are clipped to 0.5% and 99.5% for this, as the
    paper does. prior_objective is empty (no stated prior for the person's own risk).
evid-reasoning treats the reported average as a noisy reading of an unobserved belief
(its decisions of 2026-12-02); here, as in the paper, it is taken at face value.

Kept: the 186 people who pass the attention check (check_77 == 77), as the paper. The
order of the events and of the two first questions is not in the file, so `trial` is
the event number. Subject ids are the row number (Qualtrics response ids are dropped).

Input: data/raw/powell2022/life-events-large-2021-12-14.csv, copied from the paper's
public repository (MIT licence), file data/life-events-large-2021-12-14.csv.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from common import RAW, logit, to_extra, write_dataset

DS = "powell2022"
SRC = "powell2022/life-events-large-2021-12-14.csv"
CLIP = 0.005

# Event number -> (wording, true base rate in %), from the paper's README and Rmd (L46-67).
EVENTS = {
    1: ("be a victim of a car break-in", 76), 2: ("die before the age of 80", 41),
    3: ("suffer heart failure", 31), 4: ("die before the age of 70", 18), 5: ("suffer a stroke", 17),
    6: ("be physically assaulted by a stranger", 26), 7: ("be diagnosed with any kind of cancer", 40),
    8: ("become divorced", 45), 9: ("have cataracts", 65), 10: ("be diagnosed with skin cancer", 3),
    11: ("become a homeowner", 82), 12: ("live past 90 years old", 11), 13: ("maintain a healthy weight", 58),
    14: ("have an achievement recognized by the press", 3),
    15: ("have the financial security to retire comfortably at 65", 22), 16: ("live past 100 years old", 1),
    17: ("be in a marriage that lasts at least 10 years", 61),
    18: ("be earning more than $75k/yr within 5 years", 16),
    19: ("be earning more than $100k/yr within 5 years", 9),
    20: ("make it through all of next year without catching a cold", 23),
}


def main() -> None:
    wide = pd.read_csv(RAW / SRC, dtype=str)
    assert len(wide) == 197
    wide = wide[(wide["DistributionChannel"] == "anonymous") & (wide["Progress"] == "100")]
    wide = wide[pd.to_numeric(wide["check_77"], errors="coerce") == 77].reset_index()
    assert len(wide) == 186
    lot = {"Strongly disagree": 0, "Somewhat disagree": 1, "Neutral": 2, "Somewhat agree": 3, "Strongly agree": 4}

    rows = []
    for i, w in wide.iterrows():
        # LOT-R optimism: items 1, 4, 10 scored, 3, 7, 9 reversed; 2, 5, 6, 8 are fillers.
        sc = {k: lot.get(str(w[f"lotr_{k}"]).strip()) for k in (1, 3, 4, 7, 9, 10)}
        lotr = (sum(sc[k] for k in (1, 4, 10)) + sum(4 - sc[k] for k in (3, 7, 9))
                if all(v is not None for v in sc.values()) else np.nan)
        for j, (text, rate) in EVENTS.items():
            rows.append({"row": int(w["index"]), "subj": i + 1, "event": j, "text": text, "rate": rate / 100,
                         "own_before": float(w[f"{j}_P1"]) / 100, "average": float(w[f"{j}_B1"]) / 100,
                         "own_after": float(w[f"{j}_S2"]) / 100, "negative": j <= 10, "lot_r": lotr})
    d = pd.DataFrame(rows)
    llr = logit(d["rate"]) - logit(d["average"].clip(CLIP, 1 - CLIP))
    # Good news as the paper codes it: the true rate is better for the person than they thought.
    d["good_news"] = np.where(d["negative"], d["rate"] < d["average"], d["rate"] > d["average"])

    out = pd.DataFrame(index=d.index)
    out["dataset"] = DS
    out["study"] = "main"
    out["source_file"] = SRC
    out["source_row"] = d["row"].astype(str) + ":event" + d["event"].astype(str)
    out["subject_id"] = f"{DS}:main:" + d["subj"].astype(str)
    out["trial"] = d["event"] - 1           # event order not recorded
    out["round"] = 0
    out["condition"] = ""
    out["item_id"] = "event" + d["event"].astype(str)
    out["item_desc"] = "own chance to " + d["text"] + " (true base rate " + (100 * d["rate"]).round().astype(int).astype(str) + "%)"
    out["task_domain"] = "other"
    out["hypothesis"] = "event happens to me"
    out["prior_reported"] = d["own_before"]
    out["posterior_reported"] = d["own_after"]
    out["signal_desc"] = ("true base rate " + (100 * d["rate"]).round().astype(int).astype(str) + "%, against own estimate "
                          "of the average person's chance " + (100 * d["average"]).round().astype(int).astype(str) + "%")
    out["signal_dir"] = np.sign(llr)
    out["n_signals"] = 1
    out["log_lr"] = llr
    out["response_scale"] = "typed number 0-100"
    d["true_base_rate"] = d["rate"]
    d["reported_average_chance"] = d["average"]
    d["event_negative"] = d["negative"]
    d["good_news"] = d["good_news"].astype(bool)
    d["lot_r_optimism"] = d["lot_r"]
    out["extra"] = to_extra(d, ["true_base_rate", "reported_average_chance", "event_negative", "good_news",
                                "lot_r_optimism"])
    assert len(out) == 186 * 20
    write_dataset(out, DS)


if __name__ == "__main__":
    main()
