"""Convert Dickinson (2025, Economic Inquiry) Study 2: updating on political statements.

Design (Study 2; 503 participants after the authors' drop of an empty code): four
political statements, shown in random order, plus an unpaid practice statement shown
first. For each, a baseline P(statement true) on a 0-100 slider, then four signals,
each "TRUE" or "FALSE" and described as right 3 times in 4 (likelihood ratio 3), each
followed by a new report. Only the current signal and the previous report are on
screen. The practice statement is study "study2_practice". One output row per post-signal report (rounds 0-3); the baseline report is the
prior_reported of round 0 and each later report the prior of the next, as in hill2017.

The column mapping follows evid-reasoning's code/harmonize_dickinson2025.R (read, not
run): the analysis file gives reports and signals, the survey export gives the order
the statements were shown in and page-submit times. Mapping notes and flags are in
evid-reasoning's docs/data-cards/dickinson2025.md, e.g. statement 2's coded truth value
is doubtful (which does not affect anything that uses only the stated likelihood ratio)
and the ideology code is not an ordered scale (both kept in `extra`).

Inputs, extracted from data/raw/dickinson2025/ICPSR_207846-V5.1.zip (openICPSR
E207846 V5, downloaded by hand; needs a login):
  ICPSR_207846-V5.1/STATA-data-and-command-files/Study 2 Data Set.dta
  ICPSR_207846-V5.1/Raw-Data-Files/STUDY 2 RAW DATA Details.xlsx  (needs openpyxl:
    uv run --with openpyxl python scripts/convert_data/dickinson2025.py)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from common import RAW, to_extra, write_dataset

DS = "dickinson2025"
PKG = "dickinson2025/ICPSR_207846-V5.1"
DTA = f"{PKG}/STATA-data-and-command-files/Study 2 Data Set.dta"
XLSX = f"{PKG}/Raw-Data-Files/STUDY 2 RAW DATA Details.xlsx"
ACC = 0.75

# Authors' numbering; truth value as the study coded it (Table 1; statement 2 doubtful).
STATEMENTS = {
    "teststatement": ("practice", True, "The average temperature on Mars, as a whole, is -81 degrees Fahrenheit"),
    "statement1": ("statement1", True, "Median household incomes grew, and both the poverty rate and jobless rate of "
                   "racial minorities fell from 2017 through 2019 while Donald Trump was president"),
    "statement2": ("statement2", False, "There were more U.S. COVID-19 deaths during the first 9 months of the pandemic "
                   "when Donald Trump was president than there were in the first 9 months of the Joe Biden presidency"),
    "statement3": ("statement3", True, "A careful analysis of the 2020 U.S. Presidential election data found no evidence "
                   "that systematic voter fraud harmed incumbent President Trump and helped elect Joe Biden to the presidency"),
    "statement4": ("statement4", False, "Between 2009 and 2016 when Barack Obama was president, European countries were "
                   "less confident that the U.S. would do the right thing regarding world affairs than between 2001 and "
                   "2008 when George W. Bush was president"),
}
# Page-submit timer of each page (baseline, signals 1-4), from the R harmonizer.
TIMERS = {
    "teststatement": ["Q812", "Q815", "Q821", "Q827", "Q833"],
    "statement1": ["Q652", "Q667", "Q679", "Q681", "Q682"],
    "statement2": ["Q781", "Q784", "Q790", "Q796", "Q802"],
    "statement3": ["Q845", "Q848", "Q854", "Q860", "Q866"],
    "statement4": ["Q878", "Q881", "Q887", "Q893", "Q899"],
}
SLIDERS = {
    "teststatement": ["Probtestbl_1"] + [f"ProbTestSignal{i}_1" for i in range(1, 5)],
    **{f"statement{k}": [f"Prob{k}bl_1"] + [f"Prob{k}signal{i}_1" for i in range(1, 5)] for k in range(1, 5)},
}
IDEOLOGY_ORDER = [1, 6, 2, 7, 3, 8, 4, 9, 5]  # Qualtrics codes, very conservative -> very liberal


def load_sheet() -> pd.DataFrame:
    # Rows 0-3 are the authors' notes, row 4 the column names, then Qualtrics' two label rows.
    sheet = pd.read_excel(RAW / XLSX, skiprows=4, dtype=str, engine="openpyxl")
    sheet = sheet[sheet["ResponseId"].astype(str).str.startswith("R_")].copy()
    sheet["subj"] = pd.to_numeric(sheet["Q309"])
    assert len(sheet) == 503 and not sheet["subj"].duplicated().any()
    return sheet


def main() -> None:
    wide = pd.read_stata(RAW / DTA, convert_categoricals=False)
    assert len(wide) == 504
    blocks = list(STATEMENTS)
    report_cols = [f"{b}{s}" for b in blocks for s in ["probbl"] + [f"psignal{i}" for i in range(1, 5)]]
    wide = wide[wide[report_cols].notna().any(axis=1)].copy()   # the authors' empty code (subj 26)
    assert len(wide) == 503
    sheet = load_sheet().set_index("subj")
    assert set(sheet.index) == set(wide["subj"])

    # Order the four paid statements were shown in ("Statement<n>..." block names joined by "|").
    order = sheet["FL_291_DO"].str.split("|")
    position = {(s, o.lower()[:10]): i for s, seq in order.items() for i, o in enumerate(seq)}

    rows = []
    for _, w in wide.iterrows():
        subj = w["subj"]
        for b in blocks:
            item, truth, text = STATEMENTS[b]
            reports = [w[f"{b}probbl"]] + [w[f"{b}psignal{i}"] for i in range(1, 5)]
            pos = -1 if b == "teststatement" else position[(subj, b)]
            for r in range(1, 5):
                sig = str(w[f"{b}signal{r}"]).strip().upper()
                assert sig in ("TRUE", "FALSE")
                slider = float(sheet.at[subj, SLIDERS[b][r]])
                assert slider == reports[r], (subj, b, r)
                rows.append({
                    "subj": subj, "block": b, "item": item, "truth": truth, "text": text,
                    "round": r - 1, "position": pos, "signal": sig,
                    "prior": reports[r - 1] / 100, "report": reports[r] / 100,
                    "baseline": reports[0] / 100,
                    "rt": float(sheet.at[subj, f"{TIMERS[b][r]}_Page Submit"]),
                    "ideology_choice_code": w["liberalscore"],
                    "ideology_position": IDEOLOGY_ORDER.index(int(w["liberalscore"])) + 1,
                    "returning_participant": bool(pd.notna(w["subjcode"])),
                    "practice_unpaid": b == "teststatement",
                })
    d = pd.DataFrame(rows)
    d = d.sort_values(["subj", "position", "round"]).reset_index(drop=True)

    sig_true = d["signal"].eq("TRUE")
    out = pd.DataFrame(index=d.index)
    out["dataset"] = DS
    # The unpaid, untimed practice statement is its own study, so analyses of the paid
    # political statements don't mix it in (the authors leave it out of every model).
    out["study"] = np.where(d["practice_unpaid"], "study2_practice", "study2")
    out["source_file"] = DTA
    out["source_row"] = d["block"] + ":signal" + (d["round"] + 1).astype(str) + ":subj" + d["subj"].astype(int).astype(str)
    out["subject_id"] = f"{DS}:" + out["study"] + ":" + d["subj"].astype(int).astype(str)
    out["trial"] = d.groupby("subj").cumcount()          # practice first, then the order shown
    out["round"] = d["round"]
    out["condition"] = np.where(d["practice_unpaid"], "practice_unpaid", "")
    out["item_id"] = d["item"]
    out["item_desc"] = d["text"] + " [coded " + np.where(d["truth"], "true", "false") + "]"
    out["task_domain"] = np.where(d["practice_unpaid"], "other", "political_fact")
    out["hypothesis"] = "statement true"
    out["prior_reported"] = d["prior"]
    out["posterior_reported"] = d["report"]
    out["signal_desc"] = "signal: " + d["signal"] + " (right 3 times in 4)"
    out["signal_dir"] = np.where(sig_true, 1, -1)
    out["n_signals"] = 1
    out["p_signal_h"] = np.where(sig_true, ACC, 1 - ACC)
    out["p_signal_not_h"] = np.where(sig_true, 1 - ACC, ACC)
    out["response_scale"] = "slider 0-100 (previous report shown as a reminder)"
    out["rt_sec"] = d["rt"]
    d["statement_true_coded"] = d["truth"]
    d["baseline_report"] = d["baseline"]
    d["statement_position"] = d["position"]
    out["extra"] = to_extra(d, ["statement_true_coded", "baseline_report", "statement_position", "ideology_choice_code",
                                "ideology_position", "returning_participant", "practice_unpaid"])
    assert len(out) == 503 * 20
    write_dataset(out, DS)


if __name__ == "__main__":
    main()
