"""Do response times say whether probability distortion comes from sampling?

If a belief is built from N mental samples, taking more samples takes longer.
So within a person, slow trials should be less noisy; and in the Bayesian
sampler, whose Beta(b, b) correction is a fixed prior, more samples also mean
less compression toward 50% (compression d = b / (N + 2b) falls as N grows).
Noise added at decision time predicts no such coupling: careful answers may be
less noisy, but the weights on prior and evidence need not change with time.

Steps, per study with per-trial response times:
  1. RT adjusted for person and item: log RT minus the subject's and the
     item's means (alternating, until stable), so a slow trial is slow for
     that person on that item, not a hard item or a slow person.
  2. Within each subject, trials split into thirds by adjusted RT.
  3. Descriptives per third: weights on prior and evidence (regression of
     reported log-odds on prior log-odds and log LR), spread around that
     third's own fitted mean (mean absolute deviation, probability scale),
     share of exact 0/100 answers, and share on the wrong side of 50% when
     Bayes is far from it (a lapse proxy). Slow minus fast differences get
     a bootstrap over subjects.
  4. Model fits per third: `llo_bias` (log-odds weights + Gaussian noise),
     `llo_sampler` and `bayesian_sampler`. For the Bayesian sampler the
     implied b = d N / (1 - 2d) is reported: the theory says b is fixed and N
     grows with time.

Outputs (under --out_dir, default results/probability_updating/rt/):
  descriptives.csv   study x RT third: weights, spread, extremes, wrong side, median RT
  differences.csv    study: slow minus fast, with bootstrap 95% intervals
  fits.csv           study x RT third x theory: NLL and parameters
  summary.md

Usage:
  uv run python main_probability_rt.py
  uv run python main_probability_rt.py --groups tappin2020/S2 hill2017/exp1 --skip_fits
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src.probability_updating.data import COMBINED, load_trials
from src.probability_updating.fit import ReportModel, fit_theory
from src.theory import Theory

REPO = Path(__file__).resolve().parent
THEORY_DIR = REPO / "theories" / "probability_updating"
OUT = REPO / "results" / "probability_updating" / "rt"
THEORIES = ["llo_bias", "llo_sampler", "bayesian_sampler"]
THIRDS = ["fast", "middle", "slow"]


def logit(p: np.ndarray, eps: float = 0.01) -> np.ndarray:
    p = np.clip(p, eps, 1 - eps)
    return np.log(p) - np.log1p(-p)


def item_key(df: pd.DataFrame) -> pd.Series:
    """The item a trial shows: the dataset's item id, else its prior and evidence."""
    cell = df["prior"].round(3).astype(str) + "|" + df["log_lr"].round(3).astype(str)
    return df["item_id"].astype(str).where(df["item_id"].notna(), cell)


def adjusted_log_rt(df: pd.DataFrame, n_iter: int = 10) -> pd.Series:
    """log RT with subject and item effects removed (alternating demeaning)."""
    r = np.log(df["rt_sec"])
    r = r - r.mean()
    has_trial = df["trial"].notna().all()
    for _ in range(n_iter):
        r = r - r.groupby(df["subject_id"]).transform("mean")
        r = r - r.groupby(df["_item"]).transform("mean")
        if has_trial:                    # early trials are slower: remove the practice effect too
            r = r - r.groupby(df["trial"]).transform("mean")
    return r


def rt_thirds(df: pd.DataFrame) -> pd.Series:
    """Within-subject thirds of adjusted RT (subjects with fewer than 3 timed trials dropped)."""
    rank = df.groupby("subject_id")["adj_rt"].rank(method="first")
    n = df.groupby("subject_id")["adj_rt"].transform("size")
    third = np.floor(3 * (rank - 1) / n).astype(int)
    return pd.Series(np.where(n >= 3, third, -1), index=df.index)


def prepare(trials: pd.DataFrame, min_rt: float) -> pd.DataFrame:
    d = trials[trials["rt_sec"].notna() & (trials["rt_sec"] > min_rt)].copy()
    d["_item"] = item_key(d)
    d["adj_rt"] = adjusted_log_rt(d)
    d["third"] = rt_thirds(d)
    return d[d["third"] >= 0]


def describe(d: pd.DataFrame) -> dict:
    """Weights, spread and extremes for one set of trials."""
    y = logit(d["response"].to_numpy())
    lp, llr = logit(d["prior"].to_numpy(), 1e-4), d["log_lr"].to_numpy()
    use_prior = np.std(lp) > 0.1
    X = np.column_stack([np.ones_like(y), lp, llr] if use_prior else [np.ones_like(y), llr])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    fitted = 1 / (1 + np.exp(-(X @ coef)))
    far = np.abs(d["bayes"] - 0.5) > 0.25
    informative = np.abs(d["log_lr"]) > 0.1
    repeat = (np.abs(d["response"] - d["prior"]) <= 0.005)[informative]
    wrong = (np.sign(d["response"] - 0.5) * np.sign(d["bayes"] - 0.5) < 0)[far]
    return {"n": len(d), "median_rt": float(d["rt_sec"].median()),
            "w_prior": float(coef[1]) if use_prior else np.nan,
            "w_evidence": float(coef[-1]),
            "spread": float(np.mean(np.abs(d["response"].to_numpy() - fitted))),
            "extreme": float(((d["response"] <= 0.005) | (d["response"] >= 0.995)).mean()),
            "wrong_side": float(wrong.mean()) if far.any() else np.nan,
            "repeat_prior": float(repeat.mean()) if informative.any() else np.nan}


def differences(d: pd.DataFrame, n_boot: int, rng: np.random.Generator) -> dict:
    """Slow minus fast, with a bootstrap over subjects."""
    keys = ["w_prior", "w_evidence", "spread", "extreme", "wrong_side", "repeat_prior"]
    point = {k: describe(d[d.third == 2])[k] - describe(d[d.third == 0])[k] for k in keys}
    subs = d["subject_id"].unique()
    by_sub = {s: g for s, g in d.groupby("subject_id")}
    boots = []
    for _ in range(n_boot):
        b = pd.concat([by_sub[s] for s in rng.choice(subs, len(subs))], ignore_index=True)
        boots.append({k: describe(b[b.third == 2])[k] - describe(b[b.third == 0])[k] for k in keys})
    B = pd.DataFrame(boots)
    out = {}
    for k in keys:
        out[k] = point[k]
        out[f"{k}_lo"], out[f"{k}_hi"] = (float(np.nanpercentile(B[k], 2.5)), float(np.nanpercentile(B[k], 97.5)))
    return out


def _fit_job(theory_name: str, group: str, third: int, d: pd.DataFrame, n_starts: int, seed: int) -> dict:
    th = Theory.from_yaml(THEORY_DIR / f"{theory_name}.yaml")
    report = ReportModel.for_data(d)
    fit = fit_theory(th, d, report=report, n_starts=n_starts, seed=seed)
    p = dict(fit.params)
    if theory_name == "bayesian_sampler":
        p["b_implied"] = p["d"] * p["N"] / max(1 - 2 * p["d"], 1e-9)
    return {"group": group, "third": THIRDS[third], "theory": theory_name, "n_trials": fit.n_trials,
            "nll_per_trial": fit.nll / fit.n_trials, "params": json.dumps({k: round(v, 4) for k, v in p.items()})}


def fmt_ci(r, k, digits=3):
    return f"{r[k]:+.{digits}f} [{r[k + '_lo']:+.{digits}f}, {r[k + '_hi']:+.{digits}f}]"


def write_summary(out: Path, args, desc: pd.DataFrame, diff: pd.DataFrame, fits: pd.DataFrame | None) -> None:
    L = ["# Response times and probability distortion", "",
         f"Studies with per-trial response times. RT is adjusted for the subject's and the item's mean log RT, then "
         f"split into thirds within each subject. Trials with RT ≤ {args.min_rt:g} s are dropped. Weights come from "
         "regressing reported log-odds (answers clipped to 1–99%) on prior log-odds and log LR; 1 is Bayesian. "
         "*Spread* is the mean absolute deviation from that third's own fitted mean (probability scale), so it "
         "measures noise net of the mean distortion. *Wrong side*: answers on the other side of 50% from Bayes, "
         "among trials where Bayes is beyond 25% or 75%. *Repeat prior*: answers within 0.5 points of the prior "
         "despite informative evidence (|log LR| > 0.1). Where trial order is recorded, the RT adjustment also "
         "removes each trial position's mean.", "",
         "## Slow minus fast thirds (95% bootstrap interval over subjects)", "",
         "| study | weight on prior | weight on evidence | spread | exact 0/100 | wrong side | repeat prior |",
         "|---|---|---|---|---|---|---|"]
    for r in diff.itertuples():
        r = r._asdict()
        L.append(f"| {r['group']} | " + " | ".join(
            "–" if not np.isfinite(r[k]) else fmt_ci(r, k) for k in ["w_prior", "w_evidence", "spread", "extreme", "wrong_side", "repeat_prior"]) + " |")
    L += ["", "## By RT third", "",
          "| study | third | n | median RT (s) | weight on prior | weight on evidence | spread | exact 0/100 | wrong side | repeat prior |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in desc.itertuples():
        f = lambda v: "–" if not np.isfinite(v) else f"{v:.3f}"
        L.append(f"| {r.group} | {r.third} | {r.n} | {r.median_rt:.1f} | {f(r.w_prior)} | {f(r.w_evidence)} | "
                 f"{f(r.spread)} | {f(r.extreme)} | {f(r.wrong_side)} | {f(r.repeat_prior)} |")
    if fits is not None and len(fits):
        L += ["", "## Model fits by RT third", "",
              "Fitted separately to each third (rounding stage included). For the Bayesian sampler, b is the "
              "implied Beta(b, b) correction, d N / (1 − 2d); the theory holds b fixed and lets N grow with time.", ""]
        for name in fits["theory"].unique():
            sub = fits[fits.theory == name]
            if sub.empty:
                continue
            keys = [k for k in json.loads(sub.params.iat[0]) if k not in ("round10", "round5")]
            L += [f"### {name}", "", "| study | third | NLL/trial | " + " | ".join(keys) + " |",
                  "|---|---|---|" + "---|" * len(keys)]
            for r in sub.itertuples():
                p = json.loads(r.params)
                L.append(f"| {r.group} | {r.third} | {r.nll_per_trial:.3f} | " + " | ".join(f"{p[k]:.3g}" for k in keys) + " |")
            L.append("")
    (out / "summary.md").write_text("\n".join(L) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=COMBINED)
    ap.add_argument("--groups", nargs="*", help="studies (default: every study with RTs on >90% of trials)")
    ap.add_argument("--min_rt", type=float, default=0.5, help="drop trials at or below this RT (s)")
    ap.add_argument("--n_boot", type=int, default=300)
    ap.add_argument("--theories", nargs="*", default=THEORIES)
    ap.add_argument("--n_starts", type=int, default=3)
    ap.add_argument("--skip_fits", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", type=Path, default=OUT)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    trials = load_trials(args.data)
    cover = trials.groupby("group")["rt_sec"].apply(lambda x: x.notna().mean())
    groups = args.groups or sorted(cover[cover > 0.9].index)
    data = {g: prepare(trials[trials.group == g], args.min_rt) for g in groups}

    desc_rows, diff_rows = [], []
    for g, d in data.items():
        for t in range(3):
            desc_rows.append({"group": g, "third": THIRDS[t], **describe(d[d.third == t])})
        diff_rows.append({"group": g, "n_subjects": d.subject_id.nunique(), **differences(d, args.n_boot, rng)})
        print(f"{g}: {len(d)} trials, {d.subject_id.nunique()} subjects")
    desc, diff = pd.DataFrame(desc_rows), pd.DataFrame(diff_rows)
    desc.to_csv(args.out_dir / "descriptives.csv", index=False)
    diff.to_csv(args.out_dir / "differences.csv", index=False)

    fits = None
    if not args.skip_fits:
        jobs = [(name, g, t, d[d.third == t], args.n_starts, args.seed)
                for g, d in data.items() for t in range(3) for name in args.theories]
        jobs.sort(key=lambda j: -len(j[3]))
        print(f"fitting {len(jobs)} models ...")
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            fits = pd.DataFrame(pool.map(_fit_job, *zip(*jobs)))
        fits["third"] = pd.Categorical(fits["third"], THIRDS, ordered=True)
        fits = fits.sort_values(["theory", "group", "third"])
        fits.to_csv(args.out_dir / "fits.csv", index=False)

    write_summary(args.out_dir, args, desc, diff, fits)
    print((args.out_dir / "summary.md").read_text())


if __name__ == "__main__":
    main()
