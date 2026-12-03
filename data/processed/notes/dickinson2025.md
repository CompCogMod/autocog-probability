# dickinson2025 — Dickinson (2025), Economic Inquiry, Study 2 (updating on political statements)

Converter: `scripts/convert_data/dickinson2025.py` → `data/processed/dickinson2025.csv.gz` (10,060 rows: 503 people × 16 paid
updates in `study2`, and × 4 practice updates in `study2_practice`). Source: openICPSR E207846 V5
(`data/raw/dickinson2025/ICPSR_207846-V5.1.zip`, downloaded by hand; it needs a login). Only two files are extracted from it:
`STATA-data-and-command-files/Study 2 Data Set.dta` and `Raw-Data-Files/STUDY 2 RAW DATA Details.xlsx`. Reading the xlsx needs
`openpyxl`: `uv run --with openpyxl python scripts/convert_data/dickinson2025.py`.

**Licence:** reported as CC BY 4.0 (evid-reasoning data card, flag 2), but not confirmed; the package states no terms. It is in
`RESTRICTED` in `combine.py`, so it goes only into the git-ignored `all_datasets_full.csv.gz`.

## Design
- **Statements.** Four political statements, shown in random order (Table 1 of the paper; the coded truth values are TRUE,
  FALSE, TRUE, FALSE). Each one has a baseline P(true) on a 0–100 slider, then four signals. Each signal is "TRUE" or "FALSE",
  described as right 3 times in 4, and drawn independently to match the coded truth with probability 3/4. A new report follows
  each signal. Only the current signal and the previous report are on screen.
- **Practice.** An unpaid, untimed practice statement (Mars temperature, coded true) is always first. The authors leave it out
  of every model; here it is its own study, `study2_practice`, with `task_domain` "other".

## Column derivation
- **Rows and rounds.** One row per post-signal report, `round` 0–3. The baseline report is `prior_reported` of round 0, and each
  later report is the prior of the next round, as in hill2017.
- **Trial order.** `trial` follows the order of presentation: practice first, then the order the statements were shown in, from
  the survey export's `FL_291_DO`.
- **Signals.** `p_signal_h` / `p_signal_not_h` are 0.75 / 0.25 (TRUE) or 0.25 / 0.75 (FALSE), so `log_lr` = ±ln 3.
  `prior_objective` is NaN.
- **Response times.** `rt_sec` is the page-submit time of each signal page (timer question IDs from evid-reasoning's
  `harmonize_dickinson2025.R`).
- **Checks.** Every report in the analysis file equals the corresponding slider column in the survey export.
- **`extra` fields:**
  - `statement_true_coded`;
  - `baseline_report`;
  - `statement_position` (0–3; −1 for practice);
  - `ideology_choice_code`: the raw Qualtrics code, **not** an ordered scale;
  - `ideology_position`: 1 = very conservative … 9 = very liberal, in the order shown;
  - `returning_participant`;
  - `practice_unpaid`.

## Flags (see evid-reasoning `docs/data-cards/dickinson2025.md`)
- **Statement 2.** Its coded truth value (FALSE) is doubtful by the author's own note. Anything that uses only the stated
  likelihood ratio is unaffected.
- **Reports at the ends of the scale.** About 30% of reports on the political statements are exactly 0 or 100.
