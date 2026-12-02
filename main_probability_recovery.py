"""Model recovery for the probability-updating theories, on the human studies' own designs.

For each study design (the stimuli of a `dataset/study` group) and each
generating theory, simulate responses with that theory's best-fitting
parameters for the study (from `fits.csv`, including the shared rounding
stage and the study's response scale), then fit every theory to the
simulated data and score it with BIC. The resulting confusion matrix shows
which theories each design can tell apart.

To compare designs at equal cost, each simulated dataset keeps whole subjects
of the real study, subsampled to about `--max_trials` trials.

Outputs (under --out_dir, default results/probability_updating/recovery/):
  recovery_fits.csv   one row per (study, generating theory, replication, fitted theory)
  summary.md          confusion matrices (BIC winner) per study and pooled, plus margins

Usage:
  uv run python main_probability_recovery.py                       # default designs
  uv run python main_probability_recovery.py --groups enke_graeber2023/A_beliefs --reps 2
  # a new design (e.g. the item-information test): each simulated person does every row
  # `trials` times; generating parameters come from each study in --groups
  uv run python main_probability_recovery.py --design_csv results/probability_updating/item_info/selected_test.csv \
      --n_subjects 50 --out_dir results/probability_updating/recovery_assembled_test
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from src.probability_updating.data import COMBINED, N_BINS, load_trials, stimulus_from_frame
from src.probability_updating.fit import (
    ReportModel,
    fit_theory,
    information_criteria,
    load_theories,
    n_params,
    predict_responses,
)

REPO = Path(__file__).resolve().parent
THEORY_DIR = REPO / "theories" / "probability_updating"
FITS = REPO / "results" / "probability_updating" / "comparison" / "fits.csv"
OUT = REPO / "results" / "probability_updating" / "recovery"
DEFAULT_GROUPS = [
    "enke_graeber2023/A_beliefs",   # urns, objective priors, wide evidence range, percent scale
    "augenblick2025/1b",            # objective priors near 50%, precise box responses
    "tappin2020/S2",                # reported priors, political facts
    "mobius2022/main",              # reported priors, ego, 4 sequential signals
    "xie_hayes2022/expt3",          # objective priors, coarse 0-10 scale
]


def study_design(trials: pd.DataFrame, group: str, max_trials: int, seed: int) -> pd.DataFrame:
    """The study's trials, keeping whole subjects, subsampled to about `max_trials` rows."""
    d = trials[trials["group"] == group]
    subjects = d["subject_id"].unique()
    per_subject = len(d) / len(subjects)
    n_keep = min(len(subjects), max(int(round(max_trials / per_subject)), 10))
    keep = np.random.default_rng(seed).choice(subjects, size=n_keep, replace=False)
    return d[d["subject_id"].isin(keep)].reset_index(drop=True)


def item_design(items: pd.DataFrame, n_subjects: int, label: str) -> pd.DataFrame:
    """Every simulated person does each item `trials` times (default once); objective priors."""
    reps = items["trials"].astype(int) if "trials" in items else pd.Series(1, index=items.index)
    one = items.loc[items.index.repeat(reps), ["prior", "log_lr"]].reset_index(drop=True)
    lo = np.log(one["prior"]) - np.log1p(-one["prior"])
    one = one.assign(prior_is_objective=1.0, n_signals=1.0, signal_dir=np.sign(one["log_lr"]),
                     bayes=1.0 / (1.0 + np.exp(-(lo + one["log_lr"]))))
    design = pd.concat([one.assign(subject_id=f"{label}:{k}") for k in range(n_subjects)], ignore_index=True)
    return design.assign(dataset=label, study="sim", group=label)


def simulate(theory, params: dict, design: pd.DataFrame, report: ReportModel, seed: int) -> pd.DataFrame:
    """Draw one response per trial from the theory's predicted response distribution."""
    probs = predict_responses(theory, params, stimulus_from_frame(design), report)
    probs = probs / probs.sum(axis=1, keepdims=True)
    u = np.random.default_rng(seed).random(len(probs))[:, None]
    bins = np.minimum((probs.cumsum(axis=1) < u).sum(axis=1), N_BINS - 1)
    out = design.copy()
    out["response_bin"] = bins
    out["response"] = bins / (N_BINS - 1)
    return out


def _job(group: str, gen: str, rep: int, fit_names: list[str], design: pd.DataFrame,
         gen_params: dict, report_step: int, rounding: bool, n_starts: int, n_screen: int,
         seed: int) -> list[dict]:
    theories = load_theories([THEORY_DIR / f"{n}.yaml" for n in sorted(set(fit_names) | {gen})])
    report = ReportModel(step=report_step, rounding=rounding)
    data = simulate(theories[gen], gen_params, design, report, seed)
    rows = []
    for name in fit_names:
        t0 = time.time()
        fit = fit_theory(theories[name], data, report=report, n_starts=n_starts, n_screen=n_screen,
                         seed=seed)
        k = n_params(theories[name], report)
        rows.append({"group": group, "generator": gen, "rep": rep, "fitted": name,
                     "n_trials": len(data), "n_subjects": data["subject_id"].nunique(), "k": k,
                     "nll": fit.nll, **information_criteria(fit.nll, k, len(data)),
                     "params": json.dumps({p: round(v, 4) for p, v in fit.params.items()}),
                     "seconds": round(time.time() - t0, 1)})
    return rows


def confusion(df: pd.DataFrame, score: str = "bic") -> pd.DataFrame:
    """Share of datasets generated by each theory (rows) won by each fitted theory (columns)."""
    best = df.loc[df.groupby(["group", "generator", "rep"])[score].idxmin()]
    m = pd.crosstab(best["generator"], best["fitted"], normalize="index")
    names = sorted(set(df["generator"]) | set(df["fitted"]))
    return m.reindex(index=sorted(df["generator"].unique()), columns=names, fill_value=0.0)


def margins(df: pd.DataFrame, score: str = "bic") -> pd.DataFrame:
    """Per dataset: BIC of the generator minus the best other theory, per trial (negative = recovered)."""
    rows = []
    for (g, gen, rep), d in df.groupby(["group", "generator", "rep"]):
        own = d.loc[d["fitted"] == gen, score]
        if own.empty:
            continue
        other = d[d["fitted"] != gen]
        best_other = other.loc[other[score].idxmin()]
        rows.append({"group": g, "generator": gen, "rep": rep,
                     "margin_per_trial": (own.iat[0] - best_other[score]) / d["n_trials"].iat[0],
                     "closest_rival": best_other["fitted"]})
    return pd.DataFrame(rows)


def write_summary(df: pd.DataFrame, out: Path) -> None:
    def table(m: pd.DataFrame) -> list[str]:
        cols = list(m.columns)
        lines = ["| generated \\ recovered | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
        for g, r in m.iterrows():
            lines.append(f"| {g} | " + " | ".join(f"**{v:.2f}**" if c == g else (f"{v:.2f}" if v else "·")
                                                 for c, v in r.items()) + " |")
        return lines

    mg = margins(df)
    lines = ["# Model recovery on the human study designs", "",
             "Each cell: share of simulated datasets generated by the row theory (with its best-fitting "
             "parameters for that study) on which the column theory has the lowest BIC. Diagonal = "
             "correct recovery. Margin = (BIC of the generator − BIC of its closest rival) per trial; "
             "negative means the generator wins.", ""]
    overall = confusion(df)
    acc = float(np.mean([overall.loc[g, g] if g in overall.columns else 0.0 for g in overall.index]))
    lines += [f"## Pooled over designs (mean recovery {acc:.2f})", "", *table(overall), ""]
    lines += ["## Recovery rate by design", "", "| design | trials | mean recovery | median margin/trial |",
              "|---|---|---|---|"]
    for g, d in df.groupby("group"):
        m = confusion(d)
        acc_g = float(np.mean([m.loc[x, x] if x in m.columns else 0.0 for x in m.index]))
        lines.append(f"| {g} | {d['n_trials'].iat[0]} | {acc_g:.2f} | "
                     f"{mg.loc[mg['group'] == g, 'margin_per_trial'].median():.4f} |")
    lines.append("")
    for g, d in df.groupby("group"):
        lines += [f"## {g}", "", *table(confusion(d)), ""]
        sub = mg[mg["group"] == g].sort_values("margin_per_trial", ascending=False)
        lines += ["| generator | margin/trial | closest rival |", "|---|---|---|"]
        lines += [f"| {r.generator} | {r.margin_per_trial:+.4f} | {r.closest_rival} |" for r in sub.itertuples()]
        lines.append("")
    (out / "summary.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--groups", nargs="*", default=DEFAULT_GROUPS)
    ap.add_argument("--theories", nargs="*", help="theory stems (default: every theory in fits.csv)")
    ap.add_argument("--fits", type=Path, default=FITS)
    ap.add_argument("--data", type=Path, default=COMBINED)
    ap.add_argument("--max_trials", type=int, default=3000)
    ap.add_argument("--design_csv", type=Path,
                    help="items to test instead of the studies' own designs (prior, log_lr, optional trials); "
                         "--groups then only supplies the generating parameters")
    ap.add_argument("--n_subjects", type=int, default=50, help="simulated people for --design_csv")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--n_starts", type=int, default=2)
    ap.add_argument("--n_screen", type=int, default=32)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", type=Path, default=OUT)
    args = ap.parse_args()

    fits = pd.read_csv(args.fits)
    names = args.theories or sorted(fits["theory"].unique())
    trials = load_trials(args.data)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = args.out_dir / "recovery_fits.csv"
    done = pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame()
    done_keys = set(zip(done.get("group", []), done.get("generator", []), done.get("rep", [])))

    # Rounding rates for parameter sets fitted without the rounding stage (10-point scales).
    fitted = [json.loads(p) for p in fits["params"]]
    rates = pd.DataFrame([p for p in fitted if "round10" in p])[["round10", "round5"]].median()
    custom = pd.read_csv(args.design_csv) if args.design_csv else None

    jobs = []
    for gi, group in enumerate(args.groups):
        if custom is None:
            label = group
            design = study_design(trials, group, args.max_trials, args.seed + gi)
            report = ReportModel.for_data(trials[trials["group"] == group])
        else:
            label = f"{args.design_csv.stem} @ {group} parameters"
            design = item_design(custom, args.n_subjects, args.design_csv.stem)
            report = ReportModel(step=1, rounding=True)
        for gen in names:
            row = fits[(fits["group"] == group) & (fits["theory"] == gen)]
            if row.empty:
                print(f"skip {group} {gen}: no fit")
                continue
            params = json.loads(row["params"].iat[0])
            if report.rounding:
                params = {**{k: float(rates[k]) for k in ("round10", "round5")}, **params}
            for rep in range(args.reps):
                if (label, gen, rep) in done_keys:
                    continue
                seed = args.seed + 1000 * gi + 37 * names.index(gen) + rep
                jobs.append((label, gen, rep, names, design, params,
                             report.step, report.rounding, args.n_starts, args.n_screen, seed))
    print(f"{len(jobs)} simulated datasets x {len(names)} fits, {args.workers} workers -> {out_csv}")

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_job, *j): j[:3] for j in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            key = futures[fut]
            try:
                rows = fut.result()
            except Exception as e:  # keep going; a failed cell just stays missing
                print(f"[{i}/{len(jobs)}] FAILED {key}: {type(e).__name__}: {e}")
                continue
            new = pd.DataFrame(rows)
            new.to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False)
            win = new.loc[new["bic"].idxmin(), "fitted"]
            print(f"[{i}/{len(jobs)}] {key[0]:<30} gen={key[1]:<26} rep={key[2]} -> {win}"
                  f" ({sum(r['seconds'] for r in rows):.0f}s)", flush=True)

    df = pd.read_csv(out_csv)
    write_summary(df, args.out_dir)
    print(f"\nwrote {args.out_dir}/summary.md")


if __name__ == "__main__":
    main()
