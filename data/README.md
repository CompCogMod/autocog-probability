# Probability-distortion datasets

Raw replication data for comparing theories of how probabilities are distorted in belief
updating (decision-time bias vs. noisy sampling, etc.). Everything under `raw/` is
unmodified source material; derived/harmonized files should go in `processed/`.

| Dir | Paper | Source | Status | Key data files |
|---|---|---|---|---|
| `raw/hill2017/` | Hill (2017), *Learning Together Slowly*, JOP | Dataverse doi:10.7910/DVN/LGDIZD | ✅ | `AnalysisData-long.tab`, `AnalysisData-wide.tab`, `Exper2-DataForStata.tab`, `PewWeights.tab` |
| `raw/tappin2020/` | Tappin, Pennycook & Rand (2020), *Bayesian or Biased?* | OSF zwjkd (components xqzu4, v65js, 7mh3y) | ✅ | `studies1_2/S1_data.csv`, `S2_data.csv` (+ codebooks), `control_study/Control-Study_data.csv` |
| `raw/mobius2022/` | Möbius, Niederle, Niehaus & Rosenblat (2022), *Managing Self-Confidence*, Mgmt Sci | INFORMS mnsc.2021.4294 | ✅ (manual download; replication-only terms, see below) | `data/main_session.csv` (+ codebook), `competition_session.csv`, `code/*.r` |
| `raw/buser2018/` | Buser, Gerhards & van der Weele (2018), *Responsiveness to Feedback as a Personal Trait* | OSF g96xz | ✅ | `Data.dta`, `Codes.do` |
| `raw/augenblick2025/` | Augenblick, Lazarus & Thaler (2025), *Overinference from Weak Signals…*, QJE | Dataverse doi:10.7910/DVN/EGLSZC | ✅ (git-ignored, 1.6 GB) | `Experiment/data/expt1a_cleaned.dta`, `experiment1b_data.dta`, `expt2_cleaned.dta`, raw CSVs, `benjamin2019_data.dta`; `Empirical.zip` (finance/betting-market data, left zipped) |
| `raw/enke_graeber2023/` | Enke & Graeber (2023), *Cognitive Uncertainty*, QJE | Dataverse doi:10.7910/DVN/IQ47ZB | ✅ | `replication_files_rev2/{A,B} Experiments/data/Beliefs/*.dta` (also Risk, Survey) |
| `raw/xie_hayes2022/` | Xie & Hayes (2022), *Sensitivity to Evidential Dependencies* | OSF qng93 | ✅ | `Data & Data Analysis/csv/expt1_data_{1,2}of2.csv`, `expt2/csv-participants/*.csv`, `expt3/`, model predictions |
| `raw/howe2022/` | Howe et al. (2022), *Base rate neglect and conservatism…* | GitHub perfors/probability | ✅ | `repo/Experiment{1,2,3}_Andy.csv`, `repo/datafiles/` |
| `raw/loibl2025/` | Loibl & Leuders (2025), *Bayesian Reasoning Without Numbers* (3 studies) | PsychArchives cf88c52b-… (doi:10.23668/psycharchives.21544) | ✅ (manual download; task values missing, see below) | `study{1,2,3}_data_….csv`, codebook |

## Processed data

`processed/` holds all 9 datasets converted to one shared trial-level format
(one row per elicited probability; see `processed/SCHEMA.md`):

- `processed/<dataset>.csv.gz`: one file per dataset (git-ignored).
- `processed/all_datasets_full.csv.gz`: all 9 datasets, 104,412 rows from 9,951 subjects. It is git-ignored and built locally from `raw/`. `src/probability_updating/data.py` uses it when it is present.
- `processed/all_datasets.csv.gz`: committed. It excludes Möbius and Loibl & Leuders, whose terms don't allow redistribution, leaving 98,656 rows from 8,623 subjects.
- `processed/summary.csv`: per-study coverage and how closely reported posteriors track Bayes
- `processed/notes/<dataset>.md`: design, column mapping, exclusion flags, and caveats for each dataset

Rebuild everything from `raw/`:

```bash
uv run python scripts/convert_data/combine.py --rebuild
```

The authors' exclusion criteria are kept as flags in `extra`; no rows are dropped.

## Manually downloaded datasets

Both were downloaded by hand into `raw/` on 2026-12-02.

**Möbius et al. (2022).** Download from https://services.informs.org/dataset/mnsc/download.php?doi=mnsc.2021.4294, which needs an agreement and an email address. The terms say the files are "to be used only for verifying replicability of the relevant paper's main results"; other use requires permission from all authors. Ask the authors before using this data for model comparison in anything published, or committing derived data to a public repository.

**Loibl & Leuders (2025).** Download from https://www.psycharchives.org/en/item/cf88c52b-5324-4217-a287-bfce217c9f46 (Leibniz-Psychology login). The data has each subject's posterior judgements but not the prior and likelihood values behind each case's bar charts. Those are not in the codebook or the CogSci 2024 paper either, so the rows can't be fitted until the values are filled in (`processed/notes/loibl2025.md`).

## Re-downloading

```bash
# Dataverse (whole dataset as zip)
curl -L -o x.zip "https://dataverse.harvard.edu/api/access/dataset/:persistentId/?persistentId=doi:10.7910/DVN/<ID>"
# OSF (one node's osfstorage as zip; Tappin's files live in child components)
curl -L -o x.zip "https://files.osf.io/v1/resources/<NODE>/providers/osfstorage/?zip="
```

Downloaded 2026-11-16.
