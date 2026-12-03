"""Item and test information for telling the probability-updating theories apart.

Every theory predicts a full distribution over the 101 response bins for any
item, so how much one trial says about "model A or model B?" can be computed
exactly: it is the expected log-likelihood ratio when A is true, the KL
divergence KL(P_A || P_B) between their predicted response distributions
(after the shared rounding stage). Summed over a test's items it is the
expected log-likelihood ratio per person; twice that is the expected BIC gap
before the parameter penalty.

Which parameters? Each model's population is its set of per-study best fits
(`fits.csv`). For a generator A with study s's parameters, the rival B is
refit to A's expected responses (minimum cross-entropy, i.e. the large-sample
best fit), so information measures what B cannot mimic, not where two
independent fits happen to extrapolate differently. This is T-optimal design
(Atkinson & Fedorov 1975): refit the rivals on the current test, add the items
where the refit rivals still miss, repeat (`--iterations`). A rival that can
mimic the generator everywhere (a model nested in it: `llo_bias` inside
`weak_strong_evidence`) gets ~0 information on every item; such pairs are
listed and can only be told apart by the BIC penalty.

Pipeline:
  1. Item pool: given prior x likelihood ratio grid (or `--items` CSV).
  2. Refit every rival to every generator (x study) on the whole pool, used evenly;
     information per (item, generator, rival) against those refits.
  3. Greedy test assembly: add the item (repeats allowed) that most raises
     sum over ordered pairs of log(floor + test information), which favours the
     worst-separated pairs without stalling on pairs no item can separate.
     `--objective worst` scores each pair at the study whose parameters separate it
     least (maximin over the parameter population) instead of the mean over studies.
     Then refit the rivals on the assembled test and reassemble (`--iterations`).
  4. Comparison with existing human designs (their stimuli resampled to the
     same number of trials) and with the whole grid used evenly.
  5. Fisher information: standard errors of each model's parameters for one
     person who does the chosen test.

Outputs (under --out_dir, default results/probability_updating/item_info/):
  item_pair_info.csv   item x generator x rival: mean and 10th-percentile information per trial
  item_summary.csv     item: summed and smallest pairwise information, hardest pair
  selected_test.csv    the assembled test (item, repeats)
  summary.md           test information by design, hardest pairs, parameter standard errors

Response format is not modelled beyond resolution (`--response_step`: 1 = any
whole percent, 10 = an 11-point scale), so formats can be compared only by
their resolution, not by any noise they may induce.

Usage:
  uv run python main_probability_item_info.py
  uv run python main_probability_item_info.py --n_trials 80 --response_step 10
  uv run python main_probability_item_info.py --objective worst --out_dir results/probability_updating/item_info_worst
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.probability_updating.data import COMBINED, load_trials
from src.probability_updating.fit import ROUNDING_BOUNDS, ReportModel, parameter_bounds, predict_responses
from src.theory import Theory

REPO = Path(__file__).resolve().parent
THEORY_DIR = REPO / "theories" / "probability_updating"
FITS = REPO / "results" / "probability_updating" / "comparison" / "fits.csv"
OUT = REPO / "results" / "probability_updating" / "item_info"
FLOOR = 1e-12
DEFAULT_PRIORS = [0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95]
DEFAULT_ACCURACIES = [0.55, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
DEFAULT_COMPARE = ["enke_graeber2023/A_beliefs", "augenblick2025/1b", "tappin2020/S2",
                   "mobius2022/main", "xie_hayes2022/expt3"]


# ----------------------------------------------------------------------------- items

def stimulus(prior: np.ndarray, log_lr: np.ndarray, objective: bool = True) -> dict[str, np.ndarray]:
    prior = np.asarray(prior, dtype=float)
    log_lr = np.asarray(log_lr, dtype=float)
    lo = np.log(prior) - np.log1p(-prior)
    return {"prior": prior, "prior_is_objective": np.full(len(prior), 1.0 if objective else 0.0),
            "log_lr": log_lr, "n_signals": np.ones(len(prior)), "signal_dir": np.sign(log_lr),
            "bayes": 1.0 / (1.0 + np.exp(-(lo + log_lr)))}


def item_pool(priors: list[float], accuracies: list[float]) -> pd.DataFrame:
    """Given prior x one signal of the given accuracy, favouring H or not-H, plus uninformative evidence."""
    llrs = sorted({0.0} | {s * math.log(q / (1 - q)) for q in accuracies for s in (1, -1)})
    rows = [{"prior": p, "log_lr": round(l, 6)} for p in priors for l in llrs]
    items = pd.DataFrame(rows)
    items.insert(0, "item", [f"p{r.prior:g}_llr{r.log_lr:+.2f}" for r in items.itertuples()])
    return items


def read_items(path: Path) -> pd.DataFrame:
    """CSV with `prior` and either `log_lr` or `p_signal_h` + `p_signal_not_h` (+ optional `n_signals`)."""
    items = pd.read_csv(path)
    if "log_lr" not in items:
        n = items["n_signals"] if "n_signals" in items else 1
        items["log_lr"] = n * (np.log(items["p_signal_h"]) - np.log(items["p_signal_not_h"]))
    if "item" not in items:
        items.insert(0, "item", [f"p{r.prior:g}_llr{r.log_lr:+.2f}" for r in items.itertuples()])
    return items[["item", "prior", "log_lr"]]


# ------------------------------------------------------------------------ population

def load_population(fits_path: Path, theories: list[str] | None, groups: list[str] | None
                    ) -> tuple[dict[str, Theory], list[str], dict[tuple[str, str], dict[str, float]]]:
    """Theories, the studies every theory was fit to, and {(theory, study): params incl. rounding}."""
    fits = pd.read_csv(fits_path)
    names = theories or sorted(fits["theory"].unique())
    fits = fits[fits["theory"].isin(names)]
    if groups:
        fits = fits[fits["group"].isin(groups)]
    per_group = fits.groupby("group")["theory"].nunique()
    studies = sorted(per_group[per_group == len(names)].index)
    params = {(r.theory, r.group): json.loads(r.params) for r in fits.itertuples() if r.group in studies}
    # Studies fitted without the rounding stage (10-point scales) get the median rounding rates.
    rates = pd.DataFrame([p for p in params.values() if "round10" in p])[list(ROUNDING_BOUNDS)].median()
    for p in params.values():
        for k in ROUNDING_BOUNDS:
            p.setdefault(k, float(rates[k]))
    th = {n: Theory.from_yaml(THEORY_DIR / f"{n}.yaml") for n in names}
    return th, studies, params


def predictions(theories: dict[str, Theory], studies: list[str], params: dict, stim: dict,
                report: ReportModel) -> dict[str, np.ndarray]:
    """{theory: (n_studies, n_items, 101)} predicted response distributions."""
    out = {}
    for name, th in theories.items():
        out[name] = np.stack([predict_responses(th, params[(name, s)], stim, report) for s in studies])
    return {k: np.clip(v, FLOOR, None) / np.clip(v, FLOOR, None).sum(-1, keepdims=True) for k, v in out.items()}


def kl(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """KL(p || q) over the last axis, in nats."""
    return (p * (np.log(p) - np.log(q))).sum(-1)


# ---------------------------------------------------------------------- test assembly

def greedy_test(info: np.ndarray, n_trials: int, floor: float = 0.05, max_repeats: int | None = 6,
                init: np.ndarray | None = None, objective: str = "mean",
                cells: np.ndarray | None = None) -> np.ndarray:
    """Counts per item maximising sum_pairs log(floor + test information), at most `max_repeats` per item.

    `info` is (n_pairs, n_items), information per trial already averaged over studies, or
    (n_pairs, n_studies, n_items). With 3-D info, `objective` says how studies are combined per pair:
    "mean" averages them (the 2-D case); "worst" takes the study where the pair is least separated
    (maximin over the parameter population). `cells` (n_pairs, n_studies) marks the (pair, study)
    cells that count for "worst"; cells where the rival mimics the generator on every item should be
    left out, since no item can separate them. `init` holds trials already fixed (e.g. the estimation
    block); the test is filled up to `n_trials`.
    """
    if info.ndim == 3 and objective == "mean":
        info = info.mean(1)
    if info.ndim == 3 and objective != "worst":
        raise ValueError(f"unknown objective {objective!r}")
    n_items = info.shape[-1]
    counts = np.zeros(n_items, dtype=int) if init is None else init.astype(int).copy()
    cap = max_repeats if max_repeats else n_trials
    if cap * n_items < n_trials:
        raise ValueError(f"{n_items} items x {cap} repeats can't fill {n_trials} trials")
    if info.ndim == 2:
        total = info @ counts
        for _ in range(n_trials - int(counts.sum())):
            gain = np.log(floor + total[:, None] + info).sum(0)
            gain[counts >= cap] = -np.inf
            i = int(np.argmax(gain))
            counts[i] += 1
            total += info[:, i]
        return counts
    if cells is None:
        cells = np.ones(info.shape[:2], dtype=bool)
    keep = cells.any(1)
    info, cells = info[keep], cells[keep]
    big = np.where(cells, 0.0, np.inf)[:, :, None]          # masked cells never the minimum
    total = info @ counts                                     # (pairs, studies)
    for _ in range(n_trials - int(counts.sum())):
        worst = (total[:, :, None] + info + big).min(1)       # (pairs, items)
        gain = np.log(floor + worst).sum(0)
        gain[counts >= cap] = -np.inf
        i = int(np.argmax(gain))
        counts[i] += 1
        total += info[:, :, i]
    return counts


def design_information(pair_info: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """(n_pairs, n_studies) expected log-likelihood ratio per person for a test with these item counts."""
    return pair_info @ counts


# ----------------------------------------------------------------------------- refits

def _refit(rival: str, gen_pred: np.ndarray, start: dict[str, float], stim: dict, weights: np.ndarray,
           step: int) -> dict[str, float]:
    """Rival parameters minimising cross-entropy to the generator's expected responses on weighted items."""
    th = Theory.from_yaml(THEORY_DIR / f"{rival}.yaml")
    report = ReportModel(step=step, rounding=True)
    bounds = {**parameter_bounds(th), **ROUNDING_BOUNDS}
    names = list(bounds)
    lo = np.array([bounds[n][0] for n in names])
    hi = np.array([bounds[n][1] for n in names])
    keep = weights > 0
    sub = {k: v[keep] for k, v in stim.items()}
    w = weights[keep, None] * gen_pred[keep]

    def ce(x: np.ndarray) -> float:
        try:
            q = predict_responses(th, dict(zip(names, (float(v) for v in x))), sub, report)
        except Exception:
            return 1e12
        val = float(-(w * np.log(np.clip(q, FLOOR, None))).sum())
        return val if math.isfinite(val) else 1e12

    x0 = np.clip([start[n] for n in names], lo, hi)
    res = minimize(ce, x0, method="L-BFGS-B", bounds=list(zip(lo, hi)), options={"maxiter": 150})
    best = res.x if res.fun < ce(x0) else x0
    return dict(zip(names, (float(v) for v in best)))


def refit_information(theories, studies, params, pred, stim, weights, step, workers
                      ) -> tuple[list[tuple[str, str]], np.ndarray]:
    """Ordered pairs and (n_pairs, n_studies, n_items) information against rivals refit on `weights`."""
    pairs = [(a, b) for a, b in itertools.permutations(sorted(theories), 2)]
    jobs = [(b, pred[a][si], params[(b, s)], stim, weights, step)
            for a, b in pairs for si, s in enumerate(studies)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        fitted = list(pool.map(_refit, *zip(*jobs), chunksize=8))
    report = ReportModel(step=step, rounding=True)
    info = np.empty((len(pairs), len(studies), len(stim["prior"])))
    for j, ((a, b), si) in enumerate(itertools.product(pairs, range(len(studies)))):
        q = np.clip(predict_responses(theories[b], fitted[j], stim, report), FLOOR, None)
        info[pairs.index((a, b)), si] = kl(pred[a][si], q / q.sum(-1, keepdims=True))
    return pairs, np.clip(info, 0.0, None)


# ---------------------------------------------------------------------------- Fisher

def item_fisher(theory: Theory, params: dict[str, float], stim: dict, report: ReportModel
                ) -> tuple[list[str], np.ndarray]:
    """Per-item Fisher information (n_items, k, k) for the theory's parameters (rounding rates fixed)."""
    bounds = parameter_bounds(theory)
    names = list(bounds)
    base = np.clip(predict_responses(theory, params, stim, report), FLOOR, None)
    grads = []
    for name in names:
        lo, hi = bounds[name]
        h = 1e-3 * (hi - lo)
        up, dn = min(params[name] + h, hi), max(params[name] - h, lo)
        p_up = np.clip(predict_responses(theory, {**params, name: up}, stim, report), FLOOR, None)
        p_dn = np.clip(predict_responses(theory, {**params, name: dn}, stim, report), FLOOR, None)
        grads.append((np.log(p_up) - np.log(p_dn)) / (up - dn))
    g = np.stack(grads)                                  # (k, items, 101): d log p / d parameter
    return names, np.einsum("aiy,biy->iab", g * base[None], g)


def fisher_se(theory: Theory, params: dict[str, float], stim: dict, counts: np.ndarray,
              report: ReportModel) -> dict[str, float]:
    """Standard error of each theory parameter for one person doing the test (rounding rates held fixed)."""
    used = counts > 0
    names, per_item = item_fisher(theory, params, {k: v[used] for k, v in stim.items()}, report)
    info = np.einsum("i,iab->ab", counts[used].astype(float), per_item)
    try:
        se = np.sqrt(np.clip(np.diag(np.linalg.inv(info)), 0, None))
    except np.linalg.LinAlgError:
        se = np.full(len(names), np.inf)
    return dict(zip(names, se))


def estimation_block(theories: dict[str, Theory], studies: list[str], params: dict, stim: dict,
                     report: ReportModel, estimate: list[str], n_trials: int, max_repeats: int | None
                     ) -> np.ndarray:
    """D-optimal item counts for estimating the parameters of the `estimate` theories.

    Greedily adds the item that most raises the Bayesian D-criterion: the sum over theories
    and over the studies' fitted parameters of log det of the Fisher information. Summing log
    dets (not taking log det of the average) makes every parameter set count, so a few studies
    with extreme estimates can't dominate, and it is unaffected by the parameters' units.
    Graded evidence strengths come out of this because one strength cannot pin down curvature
    in |log LR|.
    """
    mats = [item_fisher(theories[name], params[(name, s)], stim, report)[1]
            for name in estimate for s in studies]     # each (n_items, k, k)
    counts = np.zeros(len(stim["prior"]), dtype=int)
    cap = max_repeats if max_repeats else n_trials
    # A small ridge, relative to each matrix's scale, keeps log det finite before k items are in.
    totals = [1e-6 * np.einsum("iaa->", m) / m.shape[0] * np.eye(m.shape[1]) for m in mats]
    for _ in range(n_trials):
        gain = sum(np.linalg.slogdet(t[None] + m)[1] for t, m in zip(totals, mats))
        gain[counts >= cap] = -np.inf
        i = int(np.argmax(gain))
        counts[i] += 1
        totals = [t + m[i] for t, m in zip(totals, mats)]
    return counts


# ---------------------------------------------------------------------------- report

def worst_study(d: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """Per pair, information at the study where the pair is least separated (over `cells` only)."""
    w = np.where(cells, d, np.inf).min(1)
    return w[np.isfinite(w)]


def summarize_design(name: str, d: np.ndarray, threshold: float, cells: np.ndarray | None = None) -> dict:
    mean = d.mean(1)
    out = {"design": name, "min pair": mean.min(), "10th pct pair": np.percentile(mean, 10),
           "median pair": np.median(mean), f"pairs >= {threshold:g} nats": int((mean >= threshold).sum()),
           "pairs": len(mean)}
    if cells is not None:
        w = worst_study(d, cells)
        out["median worst study"] = np.median(w)
        out[f"worst study >= {threshold:g}"] = int((w >= threshold).sum())
        out["worst pairs"] = len(w)
    return out


def write_summary(out: Path, args, studies, items, pairs, designs: dict[str, np.ndarray], selected: pd.DataFrame,
                  mimic: list[tuple[str, str]], se: pd.DataFrame, item_sum: pd.DataFrame,
                  cells: np.ndarray) -> None:
    thr = args.threshold
    sep = np.array([p not in mimic for p in pairs])
    lines = ["# Item and test information", "",
             f"Expected log-likelihood ratio per person (nats) for a test of {args.n_trials} trials, "
             f"response step {args.response_step}%. Each ordered pair is generator vs rival, with the rival "
             f"refit to the generator's expected responses on that design; values are means over "
             f"{len(next(iter(designs.values()))[0])} studies' fitted parameters for the generator. "
             f"{thr:g} nats is about a BIC gap of {2 * thr:g} before the parameter penalty.", "",
             f"{len(mimic)} of {len(pairs)} ordered pairs are left out of the statistics below: the rival "
             f"mimics the generator on every item in the pool (under {args.mimic_tol:g} nats per trial), "
             "because the generator is nested in it. Only the BIC penalty can favour the simpler model there.", "",
             f"Items were chosen for the {args.objective} over studies' parameters"
             + (" (each pair counted at the study where it is least separated)."
                if args.objective == "worst" else "."), "",
             "## Test information by design", "",
             "The worst-study columns take, for each pair, the study whose fitted parameters separate it "
             "least, leaving out (pair, study) cells where the rival mimics the generator on every item.", "",
             "| design | smallest pair | 10th pct pair | median pair | pairs ≥ "
             f"{thr:g} nats | median worst study | worst study ≥ {thr:g} nats |",
             "|---|---|---|---|---|---|---|"]
    for name, d in designs.items():
        s = summarize_design(name, d[sep], thr, cells[sep])
        lines.append(f"| {name} | {s['min pair']:.2f} | {s['10th pct pair']:.2f} | {s['median pair']:.2f} | "
                     f"{s[f'pairs >= {thr:g} nats']}/{s['pairs']} | {s['median worst study']:.2f} | "
                     f"{s[f'worst study >= {thr:g}']}/{s['worst pairs']} |")
    lines += ["", "## Assembled test", "",
              f"Estimation block: {int(selected['estimation_block'].sum())} trials chosen to estimate "
              f"{', '.join(args.estimate) if args.estimate_trials else 'nothing'} (D-optimal); the rest "
              "chosen for model discrimination.", "",
              "| item | prior | log LR | Bayes | trials | of which estimation block |", "|---|---|---|---|---|---|"]
    for r in selected.itertuples():
        bayes = 1 / (1 + math.exp(-(math.log(r.prior / (1 - r.prior)) + r.log_lr)))
        lines.append(f"| {r.item} | {r.prior:g} | {r.log_lr:+.2f} | {bayes:.3f} | {r.trials} | "
                     f"{r.estimation_block or ''} |")
    full = designs["assembled test"]
    test = full.mean(1)
    worst = np.where(cells, full, np.inf).min(1)
    lines += ["", "## Hardest pairs for the assembled test", "",
              "| generator | rival | nats per person (mean over studies) | trials to reach "
              f"{thr:g} nats | worst study | nats there |", "|---|---|---|---|---|---|"]
    for i in [i for i in np.argsort(test) if sep[i]][:15]:
        per_trial = test[i] / args.n_trials
        need = f"{thr / per_trial:.0f}" if per_trial > 0 else "∞"
        ws = (f"{studies[int(np.argmin(np.where(cells[i], full[i], np.inf)))]} | {worst[i]:.2f}"
              if np.isfinite(worst[i]) else "– | –")
        lines.append(f"| {pairs[i][0]} | {pairs[i][1]} | {test[i]:.2f} | {need} | {ws} |")
    lines += ["", "## Most informative single items (summed over pairs, per trial)", "",
              "| item | summed information | smallest pair | hardest pair |", "|---|---|---|---|"]
    for r in item_sum.head(12).itertuples():
        lines.append(f"| {r.item} | {r.total:.2f} | {r.min_pair:.4f} | {r.hardest} |")
    lines += ["", "## Pairs only the BIC penalty can separate (rival mimics generator)", ""]
    lines += [f"- {a} inside {b}" for a, b in mimic] or ["- none"]
    lines += ["", "## Parameter standard errors for one person doing the assembled test", "",
              "Median over studies' fitted parameters; rounding rates held fixed.", "",
              "| theory | parameter | SE | SE without estimation block | typical fitted value |",
              "|---|---|---|---|---|"]
    for r in se.itertuples():
        lines.append(f"| {r.theory} | {r.parameter} | {r.se:.3g} | {r.se_without_block:.3g} | {r.value:.3g} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", type=Path, help="CSV item pool (default: prior x accuracy grid)")
    ap.add_argument("--priors", type=float, nargs="*", default=DEFAULT_PRIORS)
    ap.add_argument("--accuracies", type=float, nargs="*", default=DEFAULT_ACCURACIES,
                    help="signal accuracies q; each gives log LR = +-log(q/(1-q))")
    ap.add_argument("--theories", nargs="*")
    ap.add_argument("--groups", nargs="*", help="studies whose fits form the parameter population")
    ap.add_argument("--fits", type=Path, default=FITS)
    ap.add_argument("--n_trials", type=int, default=60, help="trials per person in the assembled test")
    ap.add_argument("--response_step", type=int, default=1, help="response resolution in percent")
    ap.add_argument("--threshold", type=float, default=3.0, help="nats per person counted as decisive")
    ap.add_argument("--floor", type=float, default=0.05, help="softening of the greedy objective (nats)")
    ap.add_argument("--objective", choices=["mean", "worst"], default="mean",
                    help="combine studies' parameters per pair by their mean or by the worst study")
    ap.add_argument("--max_repeats", type=int, default=6,
                    help="most trials of one item (disguised repeats); 0 = no cap")
    ap.add_argument("--compare_groups", nargs="*", default=DEFAULT_COMPARE,
                    help="human designs to compare against (their stimuli, resampled to n_trials)")
    ap.add_argument("--data", type=Path, default=COMBINED)
    ap.add_argument("--estimate", nargs="*", default=["weak_strong_evidence"],
                    help="theories whose parameters the test must also estimate (D-optimal block)")
    ap.add_argument("--estimate_trials", type=int, default=20,
                    help="trials of the test reserved for the estimation block (0 = none)")
    ap.add_argument("--iterations", type=int, default=2,
                    help="refit-and-reassemble rounds after the first assembly (T-optimal design)")
    ap.add_argument("--mimic_tol", type=float, default=0.002,
                    help="nats per trial below which a rival counts as able to mimic the generator")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", type=Path, default=OUT)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    theories, studies, params = load_population(args.fits, args.theories, args.groups)
    report = ReportModel(step=args.response_step, rounding=True)
    items = read_items(args.items) if args.items else item_pool(args.priors, args.accuracies)
    stim = stimulus(items["prior"], items["log_lr"])
    print(f"{len(items)} items, {len(theories)} theories, {len(studies)} studies' parameters")

    pred = predictions(theories, studies, params, stim, report)

    # Round 0: rivals refit on the whole pool used evenly; then refit on the assembled test.
    pool_w = np.ones(len(items))
    print(f"refitting {len(theories) * (len(theories) - 1) * len(studies)} rival fits on the whole pool ...")
    pairs, pool_info = refit_information(theories, studies, params, pred, stim, pool_w,
                                         args.response_step, args.workers)
    info = pool_info
    # (pair, study) cells the rival can mimic on every item: nested there, no item separates them.
    cells = pool_info.max(2) >= args.mimic_tol
    block = np.zeros(len(items), dtype=int)
    if args.estimate_trials and args.estimate:
        print(f"choosing {args.estimate_trials} trials to estimate {', '.join(args.estimate)} ...")
        block = estimation_block(theories, studies, params, stim, report, args.estimate,
                                 args.estimate_trials, args.max_repeats)
    counts = greedy_test(info, args.n_trials, args.floor, args.max_repeats, init=block,
                         objective=args.objective, cells=cells)
    for it in range(args.iterations):
        print(f"iteration {it + 1}: refitting rivals on the assembled test ...")
        # A little weight on every item keeps the refit from exploiting items the test never uses.
        w = counts + 0.05 * args.n_trials / len(items)
        _, info = refit_information(theories, studies, params, pred, stim, w, args.response_step, args.workers)
        new = greedy_test(info, args.n_trials, args.floor, args.max_repeats, init=block,
                         objective=args.objective, cells=cells)
        if np.array_equal(new, counts):
            break
        counts = new
    mean_info = info.mean(1)

    # Pairs the rival can mimic on the whole pool: nested, so separable only by the BIC penalty.
    pool_mean = pool_info.mean(1).max(1)                 # best single item, per trial
    mimic = [p for p, v in zip(pairs, pool_mean) if v < args.mimic_tol]

    rows = []
    for (a, b), m, p10 in zip(pairs, mean_info, np.percentile(info, 10, axis=1)):
        rows += [{"item": it, "prior": pr, "log_lr": l, "generator": a, "rival": b,
                  "info_mean": v, "info_p10": q}
                 for it, pr, l, v, q in zip(items["item"], items["prior"], items["log_lr"], m, p10)]
    pd.DataFrame(rows).to_csv(args.out_dir / "item_pair_info.csv", index=False)
    sep = np.array([p not in mimic for p in pairs])
    item_sum = pd.DataFrame({"item": items["item"], "total": mean_info[sep].sum(0),
                             "min_pair": mean_info[sep].min(0),
                             "hardest": [" vs ".join(pairs[np.flatnonzero(sep)[i]])
                                         for i in mean_info[sep].argmin(0)]})
    item_sum = item_sum.sort_values("total", ascending=False)
    item_sum.to_csv(args.out_dir / "item_summary.csv", index=False)

    selected = items.assign(trials=counts, estimation_block=block)[counts > 0].sort_values(["prior", "log_lr"])
    selected.to_csv(args.out_dir / "selected_test.csv", index=False)

    designs = {"assembled test": design_information(info, counts)}
    if block.any():
        free = greedy_test(info, args.n_trials, args.floor, args.max_repeats,
                           objective=args.objective, cells=cells)
        designs["assembled test without estimation block"] = design_information(info, free)
    even = np.full(len(items), args.n_trials / len(items))
    _, even_info = refit_information(theories, studies, params, pred, stim, even, args.response_step, args.workers)
    designs["whole grid, evenly"] = design_information(even_info, even)
    trials = load_trials(args.data) if args.compare_groups else None
    rng = np.random.default_rng(args.seed)
    for g in args.compare_groups or []:
        d = trials[trials["group"] == g]
        if d.empty:
            continue
        print(f"refitting rivals on {g} items ...")
        s_ = d.sample(n=min(args.n_trials, len(d)), random_state=int(rng.integers(1 << 31)))
        gstim = stimulus(s_["prior"].clip(1e-3, 1 - 1e-3), s_["log_lr"],
                         objective=bool(s_["prior_is_objective"].iat[0]))
        gpred = predictions(theories, studies, params, gstim, report)
        gw = np.full(len(s_), args.n_trials / len(s_))
        _, ginfo = refit_information(theories, studies, params, gpred, gstim, gw, args.response_step, args.workers)
        designs[f"{g} items"] = design_information(ginfo, gw)

    se_rows = []
    for name, th in theories.items():
        per = [fisher_se(th, params[(name, s)], stim, counts, report) for s in studies]
        per_free = ([fisher_se(th, params[(name, s)], stim, free, report) for s in studies]
                    if block.any() else per)
        for k in per[0]:
            se_rows.append({"theory": name, "parameter": k, "se": float(np.median([p[k] for p in per])),
                            "se_without_block": float(np.median([p[k] for p in per_free])),
                            "value": float(np.median([params[(name, s)][k] for s in studies]))})
    se = pd.DataFrame(se_rows)

    write_summary(args.out_dir, args, studies, items, pairs, designs, selected, mimic, se, item_sum, cells)
    print((args.out_dir / "summary.md").read_text().split("## Hardest pairs")[0])
    print(f"wrote {args.out_dir}/")


if __name__ == "__main__":
    main()
