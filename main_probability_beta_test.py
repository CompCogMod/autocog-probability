"""A short test for each person's evidence weight β, chosen to work across populations.

For the new study (30 or fewer items measuring individual updating conservatism),
this picks items from a grid of stated priors x one signal of a given accuracy so
that β is measured well for the people in *every* study we have, not on average.

People. Each study's fitted `llo_strategy_mix` (log-odds weighting α, β with
Gaussian log-odds noise σ, repeat-the-prior / evidence-only / 50% shortcuts, a lapse
rate and the shared rounding stage) describes its population. A person has their own
α and β; the rest (σ, shortcut shares, lapses, rounding) are held at the study's values.
Between-person spreads τ_α and τ_β come from main_probability_reliability.py (the
Paule-Mandel estimates; the median over studies where α wasn't estimable). Three
person types per study: β at the study's fitted value and at ± τ_β.

Criterion. For a person, the posterior variance of β given the test is the ββ entry
of (test Fisher information for (α, β) + diag(1/τ_α², 1/τ_β²))⁻¹: α is a nuisance to
be estimated alongside, and the study's spread is the prior (as in a hierarchical
fit). Reliability = 1 − posterior variance / τ_β², averaged over the person types.
Greedy assembly adds, one at a time, the item (at most --max_repeats times) that most
raises the *worst* study's reliability, ties broken by the mean.

Calibration. The strategy-mix model takes its own noise model as exact, so its Fisher
information overstates what real answers give. Each study's own items are scored at its
own length and compared with its observed split-half reliability of β; the ratio of
error variances k rescales the predictions for that study ("calibrated").

Checks:
  - Designs compared at the same length: the robust test, the robust test with signals of at
    most 90% accuracy (in case very strong evidence changes how people answer), a mix of 75/90/97% signals
    over priors 20-80% (which can also check whether β depends on strength), the test best on average
    over studies, the grid used evenly, the grid's 75%-signal items only (a common
    design), and each study's own items resampled.
  - Simulation: people drawn from each study's population (α, β normal with the
    study's spreads, clipped to the bounds) answer the robust test; β is estimated
    per person by (a) the strategy-mix likelihood with the population's other
    parameters (MAP with the study prior) and (b) the plain per-person regression of
    reported on prior log-odds and log LR (Huber), as an analyst without the model
    would. Reported: the correlation of estimated with true β, squared (the
    reliability actually achieved), next to the Fisher prediction.

Outputs: results/probability_updating/beta_test/{selected_test.csv, designs.csv, simulation.csv, summary.md}

Usage:
    uv run python main_probability_beta_test.py [--n_trials 30] [--max_repeats 2]
"""

from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import main_probability_reliability as mr
from main_probability_item_info import FLOOR, item_fisher, stimulus
from src.probability_updating.data import COMBINED, load_trials
from src.probability_updating.fit import ROUNDING_BOUNDS, ReportModel, predict_responses
from src.theory import Theory

REPO = Path(__file__).resolve().parent
OUT = REPO / "results" / "probability_updating" / "beta_test"
FITS = REPO / "results" / "probability_updating" / "comparison" / "fits.csv"
REL = REPO / "results" / "probability_updating" / "reliability" / "reliability.csv"
THEORY = "llo_strategy_mix"
PRIORS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
ACCURACIES = [0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.97]
PARAMS = ["alpha", "beta"]


def theory() -> Theory:
    return Theory.from_yaml(REPO / "theories" / "probability_updating" / f"{THEORY}.yaml")


def item_grid() -> pd.DataFrame:
    rows = [{"prior": p, "accuracy": q, "log_lr": s * math.log(q / (1 - q))}
            for p in PRIORS for q in ACCURACIES for s in (1, -1)]
    g = pd.DataFrame(rows)
    g.insert(0, "item", [f"p{r.prior:g}_{'for' if r.log_lr > 0 else 'against'}H_{r.accuracy:g}" for r in g.itertuples()])
    return g


# ------------------------------------------------------------------------------ populations

def populations(studies: list[str] | None) -> list[dict]:
    """Per study: fitted strategy-mix parameters, rounding, response step, and α/β spreads."""
    fits = pd.read_csv(FITS)
    fits = fits[fits["theory"] == THEORY]
    rel = pd.read_csv(REL)
    rel = rel[~rel["group"].isin(mr.FLAGGED)]
    tau = rel.pivot(index="group", columns="param", values="tau")
    med_alpha = float(tau["alpha"].median())
    rates = fits["params"].map(json.loads).apply(pd.Series)[list(ROUNDING_BOUNDS)].median()
    out = []
    for r in fits.itertuples():
        if r.group not in tau.index or (studies and r.group not in studies):
            continue
        p = json.loads(r.params)
        for k in ROUNDING_BOUNDS:
            p.setdefault(k, float(rates[k]))
        ta = tau.at[r.group, "alpha"] if "alpha" in tau and np.isfinite(tau.at[r.group, "alpha"]) else med_alpha
        out.append({"group": r.group, "params": p, "step": int(r.response_step),
                    "tau_alpha": max(float(ta), 0.05), "tau_beta": max(float(tau.at[r.group, "beta"]), 0.05)})
    return out


def person_types(pop: dict) -> list[dict]:
    b, t = pop["params"]["beta"], pop["tau_beta"]
    return [{**pop["params"], "beta": float(np.clip(b + k * t, 0.02, 2.98))} for k in (-1, 0, 1)]


def info_tensor(pops: list[dict], stim: dict) -> np.ndarray:
    """(studies, person types, items, 2, 2) Fisher information for (α, β), other parameters known."""
    th = theory()
    out = []
    for pop in pops:
        rep = ReportModel(step=pop["step"], rounding=True)
        per = []
        for params in person_types(pop):
            names, I = item_fisher(th, params, stim, rep)
            idx = [names.index(n) for n in PARAMS]
            per.append(I[:, idx][:, :, idx])
        out.append(np.stack(per))
    return np.stack(out)


def reliability_of(info: np.ndarray, counts: np.ndarray, pops: list[dict]) -> np.ndarray:
    """(studies,) mean over person types of 1 − posterior var(β) / τ_β²."""
    rel = np.zeros(len(pops))
    for s, pop in enumerate(pops):
        prior = np.diag([1 / pop["tau_alpha"] ** 2, 1 / pop["tau_beta"] ** 2])
        tot = np.einsum("i,piab->pab", counts.astype(float), info[s]) + prior[None]
        post = np.linalg.inv(tot)[:, 1, 1]
        rel[s] = float(np.mean(1 - post / pop["tau_beta"] ** 2))
    return rel


def greedy(info: np.ndarray, pops: list[dict], n_trials: int, max_repeats: int, objective: str) -> np.ndarray:
    counts = np.zeros(info.shape[2], dtype=int)
    for _ in range(n_trials):
        best, best_key = None, None
        for i in np.flatnonzero(counts < max_repeats):
            c = counts.copy()
            c[i] += 1
            r = reliability_of(info, c, pops)
            key = (r.min(), r.mean()) if objective == "worst" else (r.mean(), r.min())
            if best_key is None or key > best_key:
                best, best_key = i, key
        counts[best] += 1
    return counts


def own_items(pop: dict, trials: pd.DataFrame) -> tuple[np.ndarray, np.ndarray] | None:
    """A study's own (prior, log LR) mix: Fisher information (1, person types, items, 2, 2) and shares."""
    d = trials[trials["group"] == pop["group"]]
    if d.empty:
        return None
    key = pd.DataFrame({"prior": d["prior"].clip(0.005, 0.995).round(3), "log_lr": d["log_lr"].round(3)})
    u = key.value_counts(normalize=True).reset_index()
    return info_tensor([pop], stimulus(u["prior"].to_numpy(), u["log_lr"].to_numpy())), u["proportion"].to_numpy()


def calibration(pops: list[dict], trials: pd.DataFrame) -> dict[str, float]:
    """Per study: empirical error variance / Fisher error variance, at the study's own items and length.

    The model's Fisher information assumes the strategy mixture is exactly right; real answers have item
    effects and heavier tails, so it overstates reliability. The ratio k scales the predicted error variance
    so that a study's own design reproduces its observed split-half reliability of β.
    """
    rel = pd.read_csv(REL)
    rel = rel[rel["param"] == "beta"].set_index("group")
    k = {}
    for pop in pops:
        own = own_items(pop, trials)
        if own is None or pop["group"] not in rel.index:
            continue
        r = rel.loc[pop["group"]]
        sh = r["split_half"]
        if not np.isfinite(sh) or sh <= 0:
            continue
        rf = float(reliability_of(own[0], own[1] * r["trials_per_person"], [pop])[0])
        k[pop["group"]] = ((1 - sh) / sh) / ((1 - rf) / rf)
    med = float(np.median(list(k.values())))
    return {pop["group"]: k.get(pop["group"], med) for pop in pops}


def calibrated(rel: float, k: float) -> float:
    return 1.0 / (1.0 + k * (1 - rel) / rel) if rel > 0 else 0.0


# ------------------------------------------------------------------------------- simulation

def _simulate(args: tuple) -> dict:
    pop, grid_items, counts, n_people, seed = args
    rng = np.random.default_rng(seed)
    th = theory()
    rep = ReportModel(step=pop["step"], rounding=True)
    used = counts > 0
    prior = np.repeat(grid_items["prior"].to_numpy()[used], counts[used])
    llr = np.repeat(grid_items["log_lr"].to_numpy()[used], counts[used])
    stim = stimulus(prior, llr)
    a0, b0 = pop["params"]["alpha"], pop["params"]["beta"]
    ta, tb = pop["tau_alpha"], pop["tau_beta"]
    true_a = np.clip(a0 + ta * rng.normal(size=n_people), 0.0, 3.0)
    true_b = np.clip(b0 + tb * rng.normal(size=n_people), 0.0, 3.0)
    est_map, est_reg = [], []
    for a, b in zip(true_a, true_b):
        p = predict_responses(th, {**pop["params"], "alpha": a, "beta": b}, stim, rep)
        cum = p.cumsum(1)
        bins = (rng.random(len(prior))[:, None] > cum / cum[:, -1:]).sum(1)
        bins = np.minimum(bins, 100)

        def nlp(x):
            q = np.clip(predict_responses(th, {**pop["params"], "alpha": x[0], "beta": x[1]}, stim, rep), FLOOR, None)
            ll = np.log(q[np.arange(len(bins)), bins]).sum()
            return -ll + 0.5 * ((x[0] - a0) / ta) ** 2 + 0.5 * ((x[1] - b0) / tb) ** 2
        # L-BFGS from the population values alone sometimes stops early on this likelihood (spikes,
        # rounding), so start it from the best point of a coarse grid.
        start = min(((x, y) for x in np.linspace(0, 3, 13) for y in np.linspace(0, 3, 31)), key=nlp)
        res = minimize(nlp, start, method="L-BFGS-B", bounds=[(0, 3), (0, 3)])
        est_map.append(res.x[1] if res.fun <= nlp(start) else start[1])
        d = pd.DataFrame({"prior": prior, "log_lr": llr, "response": bins / 100})
        X, y = mr.design(d, True), mr.logit(d["response"])
        est_reg.append(mr.huber_fit(X, y)[0][-1])
    r_map = np.corrcoef(est_map, true_b)[0, 1]
    r_reg = pd.Series(est_reg).rank().corr(pd.Series(true_b).rank())
    return {"group": pop["group"], "people": n_people, "rel_model_estimate": r_map ** 2,
            "rel_regression": (2 * np.sin(np.pi * r_reg / 6)) ** 2}


# ----------------------------------------------------------------------------------- report

def write_summary(out: Path, args, pops, grid, designs: pd.DataFrame, tests: dict[str, np.ndarray], sim: pd.DataFrame,
                  k: dict[str, float]) -> None:
    f = lambda v: "–" if not np.isfinite(v) else f"{v:.2f}"
    L = ["# A short test for β that works across populations", "",
         f"Items: stated prior ({', '.join(f'{p:g}' for p in PRIORS)}) × one signal of accuracy "
         f"({', '.join(f'{q:g}' for q in ACCURACIES)}) for or against H. People: each study's fitted `{THEORY}` "
         "with person-specific α and β (β at the study value and ± τ_β); σ, shortcut shares, lapses and rounding at "
         "the study's values. Reliability = 1 − posterior var(β)/τ_β², with α estimated alongside and the study's "
         f"spreads as the prior. {len(pops)} studies (Tappin excluded).", "",
         "*Calibrated*: the model takes the strategy mixture as exactly right and so overstates reliability. Each "
         "study's predicted error variance is scaled by k = (error variance implied by its observed split-half "
         "reliability) / (Fisher error variance of its own items at its own length); a study without split-half "
         "gets the median k. k by study: " + ", ".join(f"{g} {v:.1f}" for g, v in k.items()) + ".", ""]
    for name, chosen in tests.items():
        L += [f"## The {name} test ({args.n_trials} trials, each item at most {args.max_repeats}×)", "",
              "| item | prior | signal accuracy | evidence | times |", "|---|---|---|---|---|"]
        for i in np.flatnonzero(chosen):
            r = grid.iloc[i]
            L.append(f"| {r['item']} | {r['prior']:.1f} | {r['accuracy']:.2f} | {'for' if r['log_lr'] > 0 else 'against'} H | {chosen[i]} |")
        sel = grid.loc[np.repeat(np.arange(len(grid)), chosen)]
        lp = np.log(sel["prior"] / (1 - sel["prior"]))
        agree = (np.sign(lp) * np.sign(sel["log_lr"]))
        L += ["", f"Composition: median signal accuracy {sel['accuracy'].median():.2f}; "
              f"{(sel['accuracy'] >= 0.9).mean():.0%} of trials at 90% or more; priors {sel['prior'].min():.1f}–{sel['prior'].max():.1f}; "
              f"evidence against the prior on {(agree < 0).mean():.0%} of trials, with it on {(agree > 0).mean():.0%}, "
              f"prior 50% on {(agree == 0).mean():.0%}.", ""]
    L += ["## Predicted reliability of β by design", "",
          "Model and calibrated; worst and median study.", "",
          "| design | trials | model worst | model median | calibrated worst | calibrated median | worst study (calibrated) |",
          "|---|---|---|---|---|---|---|"]
    for (name, n), g in designs.groupby(["design", "trials"], sort=False):
        w = g.loc[g["calibrated"].idxmin()]
        L.append(f"| {name} | {n} | {f(g['reliability'].min())} | {f(g['reliability'].median())} | "
                 f"{f(g['calibrated'].min())} | {f(g['calibrated'].median())} | {w['group']} |")
    wide = designs[designs["trials"] == args.n_trials].pivot(index="group", columns="design", values="calibrated")
    L += ["", f"### Calibrated reliability by study ({args.n_trials} trials)", "",
          "| study | " + " | ".join(wide.columns) + " |", "|---|" + "---|" * len(wide.columns)]
    for g, r in wide.iterrows():
        L.append(f"| {g} | " + " | ".join(f(v) for v in r) + " |")
    model = designs[designs["trials"] == args.n_trials].pivot(index="group", columns="design", values="reliability")
    if not sim.empty:
        L += ["", "## Simulation check of the robust test", "",
              f"{int(sim['people'].iloc[0])} simulated people per study answer the robust test. *Model estimate*: β by "
              "the strategy-mix likelihood with the population's other parameters (MAP); *regression*: per-person Huber "
              "regression of reported on prior log-odds and log LR. Reliability = squared correlation with true β "
              "(rank correlation converted for the regression).", "",
              "| study | predicted (model, uncalibrated) | model estimate | regression |", "|---|---|---|---|"]
        pred = model["robust (worst study)"]
        for r in sim.itertuples():
            L.append(f"| {r.group} | {f(pred.get(r.group, np.nan))} | {f(r.rel_model_estimate)} | {f(r.rel_regression)} |")
    (out / "summary.md").write_text("\n".join(L) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n_trials", type=int, default=30)
    ap.add_argument("--also", type=int, nargs="*", default=[15, 20], help="other test lengths to report")
    ap.add_argument("--max_repeats", type=int, default=2)
    ap.add_argument("--studies", nargs="*")
    ap.add_argument("--n_sim", type=int, default=300, help="simulated people per study (0 = skip)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out_dir", type=Path, default=OUT)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    pops = populations(args.studies)
    grid = item_grid()
    stim = stimulus(grid["prior"].to_numpy(), grid["log_lr"].to_numpy())
    info = info_tensor(pops, stim)
    trials = load_trials(COMBINED)
    own = {pop["group"]: o for pop in pops if (o := own_items(pop, trials)) is not None}
    k = calibration(pops, trials)
    print(f"{len(pops)} studies, {len(grid)} candidate items", flush=True)

    rows, chosen = [], None
    for n in [args.n_trials] + [m for m in args.also if m != args.n_trials]:
        capped = info.copy()
        capped[:, :, (grid["accuracy"] > 0.9).to_numpy()] = 0          # those items add nothing, so never chosen
        designs = {"robust (worst study)": greedy(info, pops, n, args.max_repeats, "worst"),
                   "robust, signals ≤ 90%": greedy(capped, pops, n, args.max_repeats, "worst"),
                   "best on average": greedy(info, pops, n, args.max_repeats, "mean"),
                   "whole grid evenly": np.full(len(grid), n / len(grid)),
                   # Spans evidence strengths, so β can also be checked for depending on strength.
                   "mixed 75/90/97%, priors 20–80%": np.where(grid["accuracy"].isin([0.75, 0.9, 0.97])
                                                            & grid["prior"].between(0.15, 0.85), 1.0, 0.0)
                   * n / (grid["accuracy"].isin([0.75, 0.9, 0.97]) & grid["prior"].between(0.15, 0.85)).sum(),
                   "75% signals, all priors": np.where(grid["accuracy"] == 0.75, n / (grid["accuracy"] == 0.75).sum(), 0.0)}
        if n == args.n_trials:
            chosen = designs["robust (worst study)"]
        for name, c in designs.items():
            if name == "robust, signals ≤ 90%" and n == args.n_trials:
                capped_choice = c
            for pop, r in zip(pops, reliability_of(info, np.asarray(c, float), pops)):
                rows.append({"design": name, "trials": n, "group": pop["group"], "reliability": r})
        for pop in pops:                                     # each study's own items, scored for its own people
            if pop["group"] in own:
                r = float(reliability_of(own[pop["group"]][0], own[pop["group"]][1] * n, [pop])[0])
                rows.append({"design": "study's own items", "trials": n, "group": pop["group"], "reliability": r})
        print(f"{n} trials done", flush=True)
    designs = pd.DataFrame(rows)
    designs["calibrated"] = [calibrated(r, k[g]) for r, g in zip(designs["reliability"], designs["group"])]
    designs.to_csv(args.out_dir / "designs.csv", index=False)
    sel = pd.concat([grid.assign(design="robust", times=chosen)[chosen > 0],
                     grid.assign(design="robust, signals <= 90%", times=capped_choice)[capped_choice > 0]])
    sel.to_csv(args.out_dir / "selected_test.csv", index=False)

    sim = pd.DataFrame()
    if args.n_sim:
        jobs = [(pop, grid, chosen, args.n_sim, k) for k, pop in enumerate(pops)]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            sim = pd.DataFrame(list(pool.map(_simulate, jobs)))
        sim.to_csv(args.out_dir / "simulation.csv", index=False)
    write_summary(args.out_dir, args, pops, grid, designs, {"robust": chosen, "robust, signals ≤ 90%": capped_choice}, sim, k)
    print((args.out_dir / "summary.md").read_text())


if __name__ == "__main__":
    main()
