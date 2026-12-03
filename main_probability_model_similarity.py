"""Are some probability-updating theories functionally equivalent or overparameterized?

Three analyses, all on one item pool (prior x likelihood-ratio grid, as in
`main_probability_item_info.py`) and all on the full predicted response
distributions (after the shared rounding stage):

1. Mimicry between theories. For a generator A at some parameters, refit
   each rival B to A's expected responses on the whole pool (minimum
   cross-entropy = the large-sample best fit, from several starts) and take
   the KL divergence per item. The best single item says how separable the
   pair is at all; the pool mean says how separable it is in a typical
   test. Done at every study's fitted parameters and at random draws from
   each theory's declared ranges, so equivalence that only holds in part of
   the parameter space shows up too.
     equivalent  B mimics A and A mimics B (merge them)
     nested      B mimics A, not the reverse (A is a special case of B;
                 only the BIC penalty can favour A when A is true)
     near        the best item gives under `--near` nats per trial: distinct
                 in principle, but hundreds of trials per person are needed
     distinct    otherwise
   "Mimics" means the best item gives under `--mimic_tol` nats per trial
   for at least `--share` of the parameter sets.

2. Identifiability within a theory. Fisher information for one pass through
   the pool, with every parameter in units of its declared range. Small
   eigenvalues are parameter combinations the data can't pin down; the
   eigenvector names the trade-off, and the inverse gives the correlation
   between estimates. Also reports how often fitted values sit on a bound
   (where a sampler with maximal N stops being a sampler).

3. Flexibility. Predictions at `--n_draws` uniform draws from each theory's
   declared ranges: the mutual information between parameters and response
   (mean over items of the Jensen-Shannon spread of the draws, in nats; the
   functional counterpart of a parameter count), and the SD across draws of
   the predicted mean response (as `prior_pred_sd` in autocog-fork's
   `compare_models.py`).

Outputs (under --out_dir, default results/probability_updating/model_similarity/):
  mimicry.csv          generator x rival x parameter set: best-item and mean information per trial
  pairs.csv            unordered pair: classification and summary in both directions
  identifiability.csv  theory x parameter set: eigenvalues, worst direction, correlations, bounds
  flexibility.csv      theory: parameters, mutual information, prediction spread
  summary.md

Usage:
  uv run python main_probability_model_similarity.py
  uv run python main_probability_model_similarity.py --theories bayesian_sampler linear_compression --n_draws 20
"""

from __future__ import annotations

import argparse
import itertools
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import main_probability_item_info as mii
from src.probability_updating.fit import ROUNDING_BOUNDS, ReportModel, parameter_bounds, predict_responses

REPO = Path(__file__).resolve().parent
OUT = REPO / "results" / "probability_updating" / "model_similarity"


# ------------------------------------------------------------------- parameter sets

def draw_parameters(theory, n: int, rounding: dict[str, float], rng: np.random.Generator
                    ) -> list[dict[str, float]]:
    """`n` uniform draws from the theory's declared ranges, with fixed rounding rates."""
    b = parameter_bounds(theory)
    return [{**{k: float(rng.uniform(lo, hi)) for k, (lo, hi) in b.items()}, **rounding} for _ in range(n)]


def median_parameters(params: dict, theory: str, studies: list[str]) -> dict[str, float]:
    keys = params[(theory, studies[0])]
    return {k: float(np.median([params[(theory, s)][k] for s in studies])) for k in keys}


# --------------------------------------------------------------------------- mimicry

def _refit_job(gen_pred: np.ndarray, rival: str, starts: list[dict[str, float]], stim: dict,
               step: int) -> tuple[np.ndarray, dict[str, float]]:
    """Information per item against the rival refit to `gen_pred` (best of several starts)."""
    th = mii.Theory.from_yaml(mii.THEORY_DIR / f"{rival}.yaml")
    report = ReportModel(step=step, rounding=True)
    weights = np.ones(len(stim["prior"]))
    best, best_par = None, None
    for start in starts:
        par = mii._refit(rival, gen_pred, start, stim, weights, step)
        q = np.clip(predict_responses(th, par, stim, report), mii.FLOOR, None)
        info = np.clip(mii.kl(gen_pred, q / q.sum(-1, keepdims=True)), 0.0, None)
        if best is None or info.sum() < best.sum():
            best, best_par = info, par
    return best, best_par


def mimicry(theories: dict, sets: dict[str, list[tuple[str, dict]]], starts: dict[str, list[dict]],
            stim: dict, step: int, workers: int) -> pd.DataFrame:
    """Rows: generator, rival, parameter set, best-item and mean information per trial."""
    report = ReportModel(step=step, rounding=True)
    jobs, meta = [], []
    for a in sorted(theories):
        for label, par in sets[a]:
            p = np.clip(predict_responses(theories[a], par, stim, report), mii.FLOOR, None)
            p = p / p.sum(-1, keepdims=True)
            for b in sorted(theories):
                if b != a:
                    jobs.append((p, b, starts[b], stim, step))
                    meta.append((a, b, label))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        out = list(pool.map(_refit_job, *zip(*jobs), chunksize=4))
    rows = []
    for (a, b, label), (info, par) in zip(meta, out):
        i = int(np.argmax(info))
        rows.append({"generator": a, "rival": b, "param_set": label,
                     "regime": "draw" if label.startswith("draw") else "fit",
                     "best_item_info": float(info[i]), "mean_info": float(info.mean()),
                     "best_item": i, "rival_params": par})
    return pd.DataFrame(rows)


def classify_pairs(m: pd.DataFrame, tol: float, near: float, share: float) -> pd.DataFrame:
    """One row per unordered pair: does each direction mimic, and the resulting class."""
    g = m.groupby(["generator", "rival"]).agg(
        mimic_share=("best_item_info", lambda x: float((x < tol).mean())),
        median_best=("best_item_info", "median"),
        p10_best=("best_item_info", lambda x: float(np.percentile(x, 10))),
        median_mean=("mean_info", "median"))
    rows = []
    for a, b in itertools.combinations(sorted(set(m["generator"]) | set(m["rival"])), 2):
        if (a, b) not in g.index or (b, a) not in g.index:
            continue
        ab, ba = g.loc[(a, b)], g.loc[(b, a)]          # ab: b refit to a (can b mimic a?)
        b_mimics_a, a_mimics_b = ab.mimic_share >= share, ba.mimic_share >= share
        if b_mimics_a and a_mimics_b:
            cls = "equivalent"
        elif b_mimics_a or a_mimics_b:
            cls = "nested"
        elif min(ab.median_best, ba.median_best) < near:
            cls = "near"
        else:
            cls = "distinct"
        inner, outer = ((a, b) if b_mimics_a else (b, a)) if cls == "nested" else ("", "")
        rows.append({"theory_a": a, "theory_b": b, "relation": cls, "special_case": inner, "of": outer,
                     "a_by_b_mimic_share": ab.mimic_share, "b_by_a_mimic_share": ba.mimic_share,
                     "a_to_b_median_best": ab.median_best, "b_to_a_median_best": ba.median_best,
                     "a_to_b_p10_best": ab.p10_best, "b_to_a_p10_best": ba.p10_best,
                     "a_to_b_median_mean": ab.median_mean, "b_to_a_median_mean": ba.median_mean})
    order = {"equivalent": 0, "nested": 1, "near": 2, "distinct": 3}
    out = pd.DataFrame(rows)
    out["_o"] = out["relation"].map(order)
    out["_m"] = out[["a_to_b_median_best", "b_to_a_median_best"]].min(1)
    return out.sort_values(["_o", "_m"]).drop(columns=["_o", "_m"]).reset_index(drop=True)


# ------------------------------------------------------------------ identifiability

def identifiability(theory_name: str, theory, label: str, par: dict, stim: dict, report: ReportModel,
                    bound_tol: float = 0.005) -> dict:
    """Fisher information for one pass through the pool, parameters scaled to their declared range."""
    b = parameter_bounds(theory)
    names, per_item = mii.item_fisher(theory, par, stim, report)
    rng = np.array([b[n][1] - b[n][0] for n in names])
    F = per_item.sum(0) * np.outer(rng, rng)
    w, V = np.linalg.eigh(F)
    cov = np.linalg.pinv(F)
    sd = np.sqrt(np.clip(np.diag(cov), 1e-300, None))
    C = cov / np.outer(sd, sd)
    np.fill_diagonal(C, 0.0)
    i, j = np.unravel_index(np.abs(C).argmax(), C.shape) if len(names) > 1 else (0, 0)
    v = V[:, 0]
    top = [t for t in np.argsort(-np.abs(v)) if abs(v[t]) >= 0.2][:3]
    on_bound = [n for n in names if min(par[n] - b[n][0], b[n][1] - par[n]) < bound_tol * (b[n][1] - b[n][0])]
    return {"theory": theory_name, "param_set": label, "regime": "draw" if label.startswith("draw") else "fit",
            "k": len(names), "min_eig": float(w[0]), "max_eig": float(w[-1]),
            "log10_cond": float(np.log10(w[-1] / max(w[0], 1e-12))),
            "se_range_units": float(1 / math.sqrt(max(w[0], 1e-12))),
            "weakest_direction": " ".join(f"{v[t]:+.2f}·{names[t]}" for t in top),
            "max_abs_corr": float(abs(C[i, j])), "corr_pair": f"{names[i]}~{names[j]}" if len(names) > 1 else "",
            "on_bound": ",".join(on_bound)}


def _ident_job(name: str, label: str, par: dict, stim: dict, step: int) -> dict:
    th = mii.Theory.from_yaml(mii.THEORY_DIR / f"{name}.yaml")
    return identifiability(name, th, label, par, stim, ReportModel(step=step, rounding=True))


# ----------------------------------------------------------------------- flexibility

def flexibility(theory, draws: list[dict], stim: dict, report: ReportModel) -> dict:
    """Mutual information between parameters and response, and spread of the predicted mean."""
    P = np.stack([np.clip(predict_responses(theory, d, stim, report), mii.FLOOR, None) for d in draws])
    P = P / P.sum(-1, keepdims=True)                              # (draws, items, 101)
    mix = P.mean(0)
    ent = lambda x: -(x * np.log(x)).sum(-1)
    mi = ent(mix) - ent(P).mean(0)                                # JS spread per item
    grid = np.linspace(0, 1, P.shape[-1])
    means = P @ grid                                              # (draws, items)
    return {"mutual_info": float(mi.mean()), "mutual_info_max_item": float(mi.max()),
            "sd_predicted_mean": float(means.std(0).mean())}


def _flex_job(name: str, draws: list[dict], stim: dict, step: int) -> dict:
    th = mii.Theory.from_yaml(mii.THEORY_DIR / f"{name}.yaml")
    return {"theory": name, "k": len(parameter_bounds(th)),
            **flexibility(th, draws, stim, ReportModel(step=step, rounding=True))}


# --------------------------------------------------------------------------- summary

def write_summary(out: Path, args, pairs: pd.DataFrame, m: pd.DataFrame, ident: pd.DataFrame,
                  flex: pd.DataFrame, n_fit: int) -> None:
    tol, near = args.mimic_tol, args.near
    L = ["# Model similarity and identifiability", "",
         f"Item pool: {args.n_items} items (priors × signal accuracies, both directions, plus uninformative "
         f"evidence), response step {args.response_step}%. Parameter sets per theory: {n_fit} studies' fits and "
         f"{args.n_draws} uniform draws from the declared ranges.", "",
         "## 1. Mimicry between theories", "",
         f"A rival *mimics* a generator at a parameter set when, refit to the generator's expected responses "
         f"on the whole pool, no item gives {tol:g} nats per trial or more. Classes use the share of parameter sets "
         f"(fits and draws together) where that happens (≥ {args.share:.0%}). *Near* pairs are distinct, but the "
         f"best item gives under {near:g} nats per trial at the median parameter set, so 3 nats per person "
         f"take over {3 / near:.0f} trials of that item.", ""]
    counts = pairs["relation"].value_counts()
    L.append(", ".join(f"{counts.get(c, 0)} {c}" for c in ["equivalent", "nested", "near", "distinct"])
             + f" of {len(pairs)} pairs.")
    L += ["", "| A | B | class | B mimics A (share of sets) | A mimics B | best item A→B, median | best item B→A, median |",
          "|---|---|---|---|---|---|---|"]
    for r in pairs[pairs["relation"] != "distinct"].itertuples():
        L.append(f"| {r.theory_a} | {r.theory_b} | {r.relation}{' (' + r.special_case + ' ⊂ ' + r.of + ')' if r.special_case else ''} | "
                 f"{r.a_by_b_mimic_share:.0%} | {r.b_by_a_mimic_share:.0%} | {r.a_to_b_median_best:.4f} | "
                 f"{r.b_to_a_median_best:.4f} |")
    L += ["", "A→B is information per trial when A generates and B is refit (how well B fails to mimic A).", "",
          "Partial mimicry (the rival mimics the generator in some parameter sets, below the class threshold):", ""]
    part = m.groupby(["generator", "rival", "regime"])["best_item_info"].apply(lambda x: (x < tol).mean()).unstack()
    part = part[(part.max(1) > 0) & (part.max(1) < 1)]
    flagged = set(map(tuple, pairs.loc[pairs["relation"].isin(["equivalent", "nested"]), ["special_case", "of"]].values))
    rows = [(g, r, row) for (g, r), row in part.iterrows() if (g, r) not in flagged]
    L += [f"- {r} mimics {g} at {row.get('fit', 0):.0%} of study fits and {row.get('draw', 0):.0%} of draws"
          for g, r, row in rows] or ["- none"]

    L += ["", "## 2. Identifiability within each theory", "",
          "Fisher information for one pass through the pool (one trial per item), with each parameter in units "
          "of its declared range. *SE* is the standard error along the worst-identified direction, in range units "
          "(above about 0.3 the data barely constrain it). *|r|* is the largest correlation between two parameter "
          "estimates. Medians over parameter sets.", "",
          "| theory | k | worst-direction SE, fits | worst-direction SE, draws | weakest direction (fits) | "
          "largest correlation (fits) | median |r| | fits with a parameter on a bound |",
          "|---|---|---|---|---|---|---|---|"]
    for name, d in ident.groupby("theory"):
        f, dr = d[d.regime == "fit"], d[d.regime == "draw"]
        mode = lambda s: s.mode().iat[0] if len(s.mode()) else ""
        bound = f["on_bound"].fillna("")
        bnames = pd.Series([b for x in bound for b in x.split(",") if b]).value_counts()
        btxt = f"{(bound != '').mean():.0%}" + (f" ({', '.join(f'{k} {v}' for k, v in bnames.items())})" if len(bnames) else "")
        # Which parameters make up the weakest direction, ignoring the coefficients' values and signs.
        dirs = f.weakest_direction.str.findall(r"·(\w+)").map(lambda x: " + ".join(sorted(x)))
        top = dirs.value_counts()
        wtxt = f"{top.index[0]} ({top.iat[0]}/{len(f)})" if len(top) else ""
        pairs_ = f.corr_pair.map(lambda x: "~".join(sorted(x.split("~"))) if x else x)
        L.append(f"| {name} | {int(d.k.iat[0])} | {f.se_range_units.median():.3g} | "
                 f"{dr.se_range_units.median():.3g} | {wtxt} | {mode(pairs_)} | "
                 f"{f.max_abs_corr.median():.2f} | {btxt} |")

    L += ["", "## 3. Flexibility", "",
          f"Over {args.n_flex_draws} uniform draws from each theory's declared ranges. *Mutual information* is how many "
          "nats one response carries about the parameters on a typical item: the functional size of the model, "
          "which can differ from its parameter count. *SD of predicted mean* is the spread of the predicted mean "
          "response across draws, in probability units.", "",
          "| theory | parameters | mutual information (nats/item) | max over items | SD of predicted mean |",
          "|---|---|---|---|---|"]
    for r in flex.sort_values("mutual_info").itertuples():
        L.append(f"| {r.theory} | {r.k} | {r.mutual_info:.3f} | {r.mutual_info_max_item:.3f} | "
                 f"{r.sd_predicted_mean:.3f} |")
    (out / "summary.md").write_text("\n".join(L) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--theories", nargs="*")
    ap.add_argument("--groups", nargs="*", help="studies whose fits are the fitted parameter sets")
    ap.add_argument("--fits", type=Path, default=mii.FITS)
    ap.add_argument("--priors", type=float, nargs="*", default=mii.DEFAULT_PRIORS)
    ap.add_argument("--accuracies", type=float, nargs="*", default=mii.DEFAULT_ACCURACIES)
    ap.add_argument("--response_step", type=int, default=1)
    ap.add_argument("--n_draws", type=int, default=10, help="random parameter sets per theory for mimicry")
    ap.add_argument("--n_flex_draws", type=int, default=200, help="random parameter sets per theory for flexibility")
    ap.add_argument("--mimic_tol", type=float, default=0.002, help="nats per trial below which a rival mimics")
    ap.add_argument("--near", type=float, default=0.02, help="best-item nats per trial below which a pair is near")
    ap.add_argument("--share", type=float, default=0.8, help="share of parameter sets that must be mimicked")
    ap.add_argument("--skip_mimicry", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", type=Path, default=OUT)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    theories, studies, params = mii.load_population(args.fits, args.theories, args.groups)
    items = mii.item_pool(args.priors, args.accuracies)
    args.n_items = len(items)
    stim = mii.stimulus(items["prior"], items["log_lr"])
    rounding = {k: float(np.median([p[k] for p in params.values()])) for k in ROUNDING_BOUNDS}
    print(f"{len(items)} items, {len(theories)} theories, {len(studies)} studies' parameters")

    sets = {n: [(s, params[(n, s)]) for s in studies]
            + [(f"draw{i}", d) for i, d in enumerate(draw_parameters(theories[n], args.n_draws, rounding, rng))]
            for n in theories}
    # Rival starts: its median fit, plus a few draws so a far-off optimum can still be found.
    starts = {n: [median_parameters(params, n, studies)] + draw_parameters(theories[n], 2, rounding, rng)
              for n in theories}

    print("identifiability ...")
    jobs = [(n, lab, par, stim, args.response_step) for n in sorted(theories) for lab, par in sets[n]]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        ident = pd.DataFrame(pool.map(_ident_job, *zip(*jobs)))
    ident.to_csv(args.out_dir / "identifiability.csv", index=False)

    print("flexibility ...")
    fjobs = [(n, draw_parameters(theories[n], args.n_flex_draws, rounding, rng), stim, args.response_step)
             for n in sorted(theories)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        flex = pd.DataFrame(pool.map(_flex_job, *zip(*fjobs)))
    flex.to_csv(args.out_dir / "flexibility.csv", index=False)

    mpath = args.out_dir / "mimicry.csv"
    if args.skip_mimicry and mpath.exists():
        m = pd.read_csv(mpath)
    else:
        n_jobs = sum(len(v) for v in sets.values()) * (len(theories) - 1)
        print(f"mimicry: {n_jobs} rival refits x {len(starts[next(iter(starts))])} starts ...")
        m = mimicry(theories, sets, starts, stim, args.response_step, args.workers)
        m.to_csv(mpath, index=False)
    pairs = classify_pairs(m, args.mimic_tol, args.near, args.share)
    pairs.to_csv(args.out_dir / "pairs.csv", index=False)

    write_summary(args.out_dir, args, pairs, m, ident, flex, len(studies))
    print((args.out_dir / "summary.md").read_text())
    print(f"wrote {args.out_dir}/")


if __name__ == "__main__":
    main()
