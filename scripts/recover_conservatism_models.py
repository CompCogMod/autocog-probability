"""Can the analysis plan's models M1-M6 be recovered, and under what response noise?

People are simulated from each of the plan's six models (evid-reasoning `docs/conservatism-v-distortion-analysis-plan.md`
§3.1-3.2; the stated prior taken as exact), with population values from the fits to Augenblick et al. (2025) Study 1b
in `design_conservatism_distortion.py`. They answer the 30 items of a design built to the plan's §3.4 requirements:
priors from 5% to 95% including 50%, evidence from uninformative to a source right 83 times in 100 (S = 1.61), and
uninformative evidence at every prior. No item is stronger than that.

Their reports carry one of four kinds of noise, each at three levels:

1. Beta with constant precision (the plan's model of record);
2. logit-normal with constant SD, centred so the model gives the mean report (the heaping prototype's noise);
3. logit-normal with an SD that rises with the strength of the evidence, as S^0.25 (the Study 1b development sample);
4. Beta, then 3% of reports replaced by random ones and every report rounded to 1, 5 or 10 points.

The levels are set by the SD of a report whose expected value is 50%: 0.09, 0.135 (about what the Beta fits to
Study 1b give) and 0.20 (about what the split-half calibration of the design simulation implied).

Each simulated dataset is fitted with all six models, by grid empirical Bayes as in the design simulation, under
the matching noise family where one is fitted (types 1-3) and under the Beta model (all types). Reported: how often
AIC picks the generating model, and how well each person's parameters and the population values are recovered.

The fits treat a report within 2 points of 0 or 100 as the interval it was rounded from (censored at 0 and 100) and
every other report by its density. The first run clipped every report to [0.5%, 99.5%] and used densities throughout
(`recovery_clipped.csv`); that made λ appear in data without it, which the check on the ends of the scale traces to
the extreme priors.

Run:  uv run python scripts/recover_conservatism_models.py [--reps 4] [--people 200] [--workers 12] [--fit-ends clipped]
      uv run python scripts/recover_conservatism_models.py --ends     (check on the ends of the scale; ~15 minutes)
      uv run python scripts/recover_conservatism_models.py --report   (rewrite summary.md from the saved CSVs)
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize
from scipy.special import betainc, expit, logit, logsumexp, ndtr
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import design_conservatism_distortion as cd  # noqa: E402

OUT = ROOT / "results" / "probability_updating" / "model_recovery"
POP_FITS = cd.OUT / "population_fits.csv"
SOURCE = "Augenblick 1b"

PLAN_MODELS = {name: cd.MODELS[name] for name in list(cd.MODELS)[:6]}
SHORT = {name: name.split("(")[-1].rstrip(")") for name in PLAN_MODELS}   # "Bayes (M1)" -> "M1"
PARAM = {"alpha": "k (α in M2/M4)", "lam": "λ", "beta": "β"}

# The design: every prior with every strength, evidence pointing toward the event (by symmetry, at priors below 50%
# it goes against the prior and above 50% with it).
PRIORS = (0.05, 0.20, 0.50, 0.80, 0.95)
ACCURACY = (0.5, 0.55, 0.60, 2 / 3, 0.75, 5 / 6)

# Noise.
TARGET_SD = {"low": 0.09, "as fitted": 0.135, "high": 0.20}
S_FLOOR = 0.05        # strength below which the rising SD stops falling (Study 1b's weakest evidence)
RISE_POWER = 0.25     # SD proportional to S^0.25 (Study 1b development sample)
CONTAMINANT = 0.03
# Shares of reports rounded to 1, 5 and 10 points, from the shares of Study 1b reports at multiples of 5 and of 10.
STEPS = {1: 0.46, 5: 0.29, 10: 0.25}
NOISE_TYPES = ("Beta", "logit-normal", "logit-normal, rising with strength", "Beta, rounded, 3% random")
FIT_FAMILIES = {"Beta": ("Beta",), "logit-normal": ("logit-normal", "Beta"),
                "logit-normal, rising with strength": ("logit-normal, rising", "Beta"),
                "Beta, rounded, 3% random": ("Beta",)}
MATCHED = {"Beta": "Beta", "logit-normal": "logit-normal", "logit-normal, rising with strength": "logit-normal, rising",
           "Beta, rounded, 3% random": "Beta"}


def design():
    acc = np.array(ACCURACY)
    rows = [(p, a, np.log(a / (1 - a))) for p in PRIORS for a in acc]
    return pd.DataFrame(rows, columns=["prior", "accuracy", "ell"])


def beta_phi(sd):
    return 0.25 / sd ** 2 - 1


def ln_sd_at_half(sigma, n=401):
    z = np.linspace(-8, 8, n) * sigma
    w = norm.pdf(z, 0, sigma)
    w /= w.sum()
    p = expit(z)
    return float(np.sqrt((w * (p - 0.5) ** 2).sum()))


def ln_sigma(sd):
    return brentq(lambda s: ln_sd_at_half(s) - sd, 1e-3, 10)


def noise_level(noise_type, level):
    sd = TARGET_SD[level]
    return beta_phi(sd) if noise_type.startswith("Beta") else ln_sigma(sd)


def item_sigma(sigma1, power, ell):
    return sigma1 * np.maximum(np.abs(ell), S_FLOOR) ** power


def ln_location(mu, sigma):
    """Latent location that makes the mean of expit(N(loc, sigma)) about mu (the prototype's mean-centring)."""
    return logit(mu) * np.sqrt(1 + np.pi * sigma ** 2 / 8)


# --------------------------------------------------------------------------- simulation

def generating_populations():
    f = pd.read_csv(POP_FITS)
    f = f[(f["source"] == SOURCE) & (f["range"] == "full")].set_index("model")
    return {name: {"source": SOURCE, "model": name, "free": free, "m": {n: f.loc[name, f"m_{n}"] for n in free},
                   "tau": {n: f.loc[name, f"tau_{n}"] for n in free}} for name, free in PLAN_MODELS.items()}


def simulate(pop, noise_type, level, n_people, seed_people, seed_noise, whole_percent=True):
    """Reports (people x items) and each person's true parameters (z scale)."""
    items = design()
    z = cd.draw_people(pop, n_people, np.random.default_rng(seed_people))
    v = cd.values(z) if z else {n: cd.FIXED[n] for n in cd.NAMES}
    mu = cd.report_mean(v["alpha"], v["gamma"], v["lam"], items["prior"].to_numpy()[None], items["ell"].to_numpy()[None],
                        v["beta"])
    mu = np.broadcast_to(mu, (n_people, len(items)))
    rng = np.random.default_rng(seed_noise)
    s = noise_level(noise_type, level)
    if noise_type.startswith("Beta"):
        y = rng.beta(mu * s, (1 - mu) * s)
    else:
        sig = s if noise_type == "logit-normal" else item_sigma(s, RISE_POWER, items["ell"].to_numpy())[None]
        y = expit(rng.normal(ln_location(mu, sig), sig))
    if noise_type == "Beta, rounded, 3% random":
        y = np.where(rng.random(y.shape) < CONTAMINANT, rng.random(y.shape), y)
        step = rng.choice(list(STEPS), size=y.shape, p=np.array(list(STEPS.values())) / sum(STEPS.values()))
        y = np.round(y * 100 / step) * step / 100
    elif whole_percent:
        y = np.round(y * 100) / 100   # people answer in whole percent
    return items, y, z


# --------------------------------------------------------------------------- fitting

@dataclass
class RData:
    """Sufficient statistics by (item, person)."""

    prior: np.ndarray
    ell: np.ndarray
    cnt: np.ndarray
    sly: np.ndarray
    sl1y: np.ndarray
    sz: np.ndarray
    sz2: np.ndarray
    # Reports near the ends taken as the interval they were rounded from (empty when the ends are clipped instead).
    edge_item: np.ndarray = None   # item of each (item, report) pair
    edge_lo: np.ndarray = None     # interval of the pair, on [0, 1]
    edge_hi: np.ndarray = None
    edge_n: np.ndarray = None      # pairs x people: 1 where the person gave that report to that item


# How the fit treats reports near the ends of the scale. "censored": a whole-percent report r at or within EDGE points of
# 0 or 100 counts as the probability of [r - 0.5, r + 0.5]% (with [0, 0.5]% and [99.5, 100]% at the ends); the others
# count by their density. "clipped": every report by its density, clipped to [Y_CLIP, 1 - Y_CLIP] (the first run).
ENDS = ("censored", "clipped")
EDGE = 2
RUN_FILES = {"censored": "recovery.csv", "clipped": "recovery_clipped.csv"}


def to_data(items, y, clip=None, ends="clipped"):
    clip = cd.Y_CLIP if clip is None else clip
    yc = np.clip(y, clip, 1 - clip).T   # items x people
    z = logit(yc)
    cnt = np.ones_like(yc)
    edge = {}
    if ends == "censored":
        r = np.round(y.T * 100).astype(int)                 # items x people, whole percent
        at_edge = (r <= EDGE) | (r >= 100 - EDGE)
        pairs = sorted({(i, r[i, p]) for i, p in zip(*np.nonzero(at_edge))})
        idx = {pr: j for j, pr in enumerate(pairs)}
        n = np.zeros((len(pairs), r.shape[1]))
        for i, p in zip(*np.nonzero(at_edge)):
            n[idx[(i, r[i, p])], p] = 1
        vals = np.array([v for _, v in pairs], dtype=float)
        edge = dict(edge_item=np.array([i for i, _ in pairs], dtype=int), edge_lo=np.clip((vals - 0.5) / 100, 0, 1),
                    edge_hi=np.clip((vals + 0.5) / 100, 0, 1), edge_n=n)
        cnt = np.where(at_edge, 0.0, 1.0)
    keep = lambda a: np.where(cnt > 0, a, 0.0)
    return RData(items["prior"].to_numpy(), items["ell"].to_numpy(), cnt, keep(np.log(yc)), keep(np.log1p(-yc)), keep(z),
                 keep(z ** 2), **edge)


def interval_logp(family, mu, s, lo, hi):
    """log P(report in [lo, hi]) for reports with mean mu: Beta precision s, or logit-normal SD s (mean-centred).

    Bins in the upper half are computed from the upper tail, so neither end loses precision."""
    up = lo >= 0.5
    if family == "Beta":
        a, b = mu * s, (1 - mu) * s
        p_low = betainc(a, b, hi) - betainc(a, b, lo)
        p_up = betainc(b, a, 1 - lo) - betainc(b, a, 1 - hi)
    else:
        loc = ln_location(mu, s)
        with np.errstate(divide="ignore"):
            zl, zh = logit(lo), logit(hi)
        p_low = ndtr((zh - loc) / s) - ndtr((zl - loc) / s)
        p_up = ndtr((loc - zl) / s) - ndtr((loc - zh) / s)
    return np.log(np.maximum(np.where(up, p_up, p_low), 1e-300))


NOISE_PARAMS = {"Beta": ("log φ",), "logit-normal": ("log σ",), "logit-normal, rising": ("log σ at S = 1", "power")}
NOISE_START = {"Beta": [np.log(10.0)], "logit-normal": [np.log(0.6)], "logit-normal, rising": [np.log(0.6), 0.2]}


def loglik(grid, data, family, noise):
    """Log-likelihood of each person's reports at each grid cell (cells x people)."""
    v = grid.val
    mu = cd.report_mean(v["alpha"][:, None], v["gamma"][:, None], v["lam"][:, None], data.prior[None], data.ell[None],
                        v["beta"][:, None])
    edge = data.edge_item is not None and len(data.edge_item) > 0
    if family == "Beta":
        phi = np.exp(noise[0])
        c, a, b = cd.beta_terms(mu, phi)
        ll = c @ data.cnt + a @ data.sly + b @ data.sl1y
        if edge:
            ll = ll + interval_logp("Beta", mu[:, data.edge_item], phi, data.edge_lo, data.edge_hi) @ data.edge_n
        return ll
    power = noise[1] if family == "logit-normal, rising" else 0.0
    sig = item_sigma(np.exp(noise[0]), power, data.ell)[None]            # 1 x items
    loc = ln_location(mu, sig)
    c0 = -np.log(sig) - 0.5 * np.log(2 * np.pi) - loc ** 2 / (2 * sig ** 2)
    const = (-(1 / (2 * sig ** 2)) @ data.sz2) - (data.sly + data.sl1y).sum(axis=0)[None]
    ll = c0 @ data.cnt + (loc / sig ** 2) @ data.sz + const
    if edge:
        ll = ll + interval_logp("LN", mu[:, data.edge_item], sig[:, data.edge_item], data.edge_lo, data.edge_hi) @ data.edge_n
    return ll


def fit(data, free, family, sizes=None):
    grid = cd.Grid(free, sizes or cd.grid_sizes(free, fine=False))
    n_noise = len(NOISE_PARAMS[family])

    def unpack(x):
        m = {n: x[n_noise + 2 * i] for i, n in enumerate(grid.free)}
        tau = {n: float(np.exp(x[n_noise + 1 + 2 * i])) for i, n in enumerate(grid.free)}
        return x[:n_noise], m, tau

    def nll(x):
        noise, m, tau = unpack(x)
        if not -3.0 < noise[0] < 7.0 or (n_noise == 2 and not -1.0 < noise[1] < 1.5):
            return 1e12
        if any(not 0.03 < t < 5 for t in tau.values()) or any(not cd.RANGE[n][0] <= m[n] <= cd.RANGE[n][1] for n in grid.free):
            return 1e12
        ll = loglik(grid, data, family, noise) + grid.log_prior(m, tau)[:, None]
        return -logsumexp(ll, axis=0).sum()

    x = np.array(NOISE_START[family] + [v for n in grid.free for v in cd.START[n]])
    for fev in (2000, 800):
        r = minimize(nll, x, method="Nelder-Mead", options={"maxiter": fev, "maxfev": fev, "xatol": 1e-3, "fatol": 1e-3,
                                                            "adaptive": True})
        x = r.x
    noise, m, tau = unpack(r.x)
    return {"noise": list(noise), "m": m, "tau": tau, "logml": -r.fun, "k": n_noise + 2 * len(grid.free), "grid": grid}


def person_posteriors(fitted, data, family):
    grid = fitted["grid"]
    ll = loglik(grid, data, family, fitted["noise"]) + grid.log_prior(fitted["m"], fitted["tau"])[:, None]
    w = np.exp(ll - logsumexp(ll, axis=0))
    out = {}
    for n in grid.free:
        mean = w.T @ grid.z[n]
        out[n] = (mean, w.T @ grid.z[n] ** 2 - mean ** 2)
    return out


def _job(args):
    gen, rep, noise_type, level, family, fitted_model, n_people, seed, ends = args
    t0 = time.time()
    pops = generating_populations()
    items, y, z = simulate(pops[gen], noise_type, level, n_people, seed, seed + 7919 * (1 + NOISE_TYPES.index(noise_type))
                           + 104729 * list(TARGET_SD).index(level))
    data = to_data(items, y, ends=ends)
    r = fit(data, PLAN_MODELS[fitted_model], family)
    row = {"generating": gen, "rep": rep, "noise": noise_type, "level": level, "fit_family": family,
           "matched": family == MATCHED[noise_type], "fitted": fitted_model, "logml": r["logml"], "k": r["k"],
           "aic": 2 * r["k"] - 2 * r["logml"], "people": n_people, "ends": ends}
    for i, p in enumerate(NOISE_PARAMS[family]):
        row[f"noise_{i}"] = r["noise"][i]
    for n in cd.NAMES:
        row[f"m_{n}"], row[f"tau_{n}"] = r["m"].get(n, np.nan), r["tau"].get(n, np.nan)
    if fitted_model == gen and z:
        post = person_posteriors(r, data, family)
        for n, (mean, var) in post.items():
            row[f"true_m_{n}"], row[f"true_tau_{n}"] = pops[gen]["m"][n], pops[gen]["tau"][n]
            row[f"r2_{n}"] = np.corrcoef(mean, z[n])[0, 1] ** 2
            row[f"rel_{n}"] = 1 - var.mean() / np.var(z[n])
        for a, b in (("alpha", "lam"), ("alpha", "beta"), ("lam", "beta")):
            if a in post and b in post:
                row[f"est_corr_{a}_{b}"] = np.corrcoef(post[a][0], post[b][0])[0, 1]
    row["seconds"] = round(time.time() - t0, 1)
    return row


def jobs(reps, n_people, seed0, ends="censored"):
    out = []
    for gi, gen in enumerate(PLAN_MODELS):
        for rep in range(reps):
            seed = seed0 + 1000 * gi + rep       # same people under every noise condition
            for noise_type in NOISE_TYPES:
                for level in TARGET_SD:
                    for family in FIT_FAMILIES[noise_type]:
                        for fitted in PLAN_MODELS:
                            out.append((gen, rep, noise_type, level, family, fitted, n_people, seed, ends))
    # slow fits first
    return sorted(out, key=lambda j: -(len(PLAN_MODELS[j[5]]) + (j[4] == "logit-normal, rising")))


# --------------------------------------------------------------------------- the ends of the scale

# Each model without distortion and the model that adds λ to it.
PLUS_LAMBDA = {"Bayes (M1)": "distortion (M3)", "evidence weight (M2)": "evidence weight + distortion (M4)",
               "strength-dependent (M5)": "strength-dependent + distortion (M6)"}
# How the reports reach the fit. The main run uses the first.
ENDS_VARIANTS = {"whole percent, clipped to [0.5%, 99.5%]": dict(whole_percent=True, clip=None, drop_extreme=False, ends="clipped"),
                 "not rounded (clipped to [10⁻⁶, 1 − 10⁻⁶])": dict(whole_percent=False, clip=1e-6, drop_extreme=False, ends="clipped"),
                 "whole percent, items at 5% and 95% priors dropped": dict(whole_percent=True, clip=None, drop_extreme=True,
                                                                           ends="clipped"),
                 f"whole percent, reports within {EDGE} points of 0 or 100 censored": dict(whole_percent=True, clip=None,
                                                                                         drop_extreme=False, ends="censored")}


def _ends_job(args):
    gen, rep, variant, n_people, seed = args
    v = ENDS_VARIANTS[variant]
    items, y, _ = simulate(generating_populations()[gen], "Beta", "as fitted", n_people, seed, seed + 7919,
                           whole_percent=v["whole_percent"])
    if v["drop_extreme"]:
        keep = items["prior"].between(0.1, 0.9).to_numpy()
        items, y = items[keep].reset_index(drop=True), y[:, keep]
    data = to_data(items, y, clip=v["clip"], ends=v["ends"])
    a, b = (fit(data, PLAN_MODELS[m], "Beta") for m in (gen, PLUS_LAMBDA[gen]))
    aic = lambda r: 2 * r["k"] - 2 * r["logml"]
    return {"generating": gen, "rep": rep, "variant": variant, "items": len(items), "d_aic": aic(b) - aic(a),
            "lam_median": expit(b["m"]["lam"]), "tau_lam": b["tau"]["lam"]}


def ends_check(reps, n_people, seed0, workers):
    """Does λ win for data without distortion only because of how the ends of the scale are handled?

    Beta noise at the as-fitted level, fitted with Beta. Same people as the main run's first replications."""
    js = [(gen, rep, variant, n_people, seed0 + 1000 * list(PLAN_MODELS).index(gen) + rep)
          for gen in PLUS_LAMBDA for rep in range(reps) for variant in ENDS_VARIANTS]
    with ProcessPoolExecutor(workers) as pool:
        return pd.DataFrame(list(pool.map(_ends_job, js, chunksize=1)))


# --------------------------------------------------------------------------- write-up

LEVELS = list(TARGET_SD)


def _ordered(df):
    """Rows in the order noise type, level, fit family (matched first)."""
    return df.assign(_t=df["noise"].map(NOISE_TYPES.index), _l=df["level"].map(LEVELS.index), _f=~df["matched"]) \
             .sort_values(["_t", "_l", "_f"], kind="stable").drop(columns=["_t", "_l", "_f"])


def _class(model, kind):
    """The update rule (M1 / M2 / M5) or whether λ is free, of a model."""
    if kind == "update":
        return {"Bayes (M1)": "Bayes", "distortion (M3)": "Bayes", "evidence weight (M2)": "k",
                "evidence weight + distortion (M4)": "k"}.get(model, "k, β")
    return "lam" in PLAN_MODELS[model]


def findings(res, ends, res_clipped=None):
    """The 'What this shows' section, computed from the censored run (res), the clipped first run and the ends check."""
    WHOLE = "Beta, rounded, 3% random"

    def tables(r):
        r, b = recovery_tables(r)
        b["update_hit"] = b["fitted"].map(lambda m: _class(m, "update")) == b["generating"].map(lambda m: _class(m, "update"))
        return r, b

    res, best = tables(res)
    share = lambda m: f"{m.mean():.0%}"
    hits = lambda b, gens: ", ".join(f"{SHORT[g]} {b.loc[b['generating'] == g, 'hit'].mean():.0%}" for g in gens)
    no_lam = list(PLUS_LAMBDA)
    m_whole = best[best["matched"] & (best["noise"] != WHOLE)]
    cell = m_whole.groupby(["noise", "level", "generating"])["hit"].mean()
    worst = cell.idxmin()
    rounded = best[best["noise"] == WHOLE]
    rnd_nolam = rounded[rounded["generating"].isin(no_lam)].groupby("level")["hit"].mean()
    beta_ln = best[(~best["matched"]) & (best["fit_family"] == "Beta")]
    lam_pick = lambda b: b["fitted"].map(lambda m: _class(m, "lam"))
    rising_m6 = beta_ln.loc[beta_ln["noise"] == "logit-normal, rising with strength", "fitted"] == "strength-dependent + distortion (M6)"
    const_nolam = beta_ln[(beta_ln["noise"] == "logit-normal") & beta_ln["generating"].isin(no_lam)]
    tr = res[(res["fitted"] == res["generating"]) & res["matched"]]
    r2 = {n: tr.groupby(["noise", "level"])[f"r2_{n}"].mean() for n in ("alpha", "lam", "beta")}
    m6 = tr[tr["generating"] == "strength-dependent + distortion (M6)"]
    lam_sd = m6.groupby(["noise", "level"])["tau_lam"].mean()
    m6_beta_ln = res[(res["fitted"] == res["generating"]) & ~res["matched"] & (res["fit_family"] == "Beta")
                     & (res["generating"] == "strength-dependent + distortion (M6)")]
    lam_sd_wrong = m6_beta_ln.groupby(["noise", "level"])["tau_lam"].mean()
    n_rep = res["rep"].nunique()
    # Nested pairs: when the smaller model generated the data, how much higher is the larger model's log marginal likelihood?
    key = ["generating", "rep", "noise", "level", "fit_family"]
    ml = res[res["matched"] & (res["noise"] != WHOLE)].pivot_table(index=key, columns="fitted", values="logml").reset_index()
    by_short = {SHORT[m]: m for m in PLAN_MODELS}
    nested = [("M1", "M3"), ("M2", "M4"), ("M5", "M6"), ("M3", "M4"), ("M4", "M6")]
    d_ml = {f"{a}/{b}": ml.loc[ml["generating"] == by_short[a], by_short[b]] - ml.loc[ml["generating"] == by_short[a], by_short[a]]
            for a, b in nested}
    d_med = [v.median() for v in d_ml.values()]
    d_up = [(v > 0).mean() for v in d_ml.values()]
    true_lam_sd = m6["true_tau_lam"].iloc[0]
    tf = {"alpha": np.exp, "lam": expit, "beta": np.exp}
    med_err = max((tf[n](tr[f"m_{n}"]) - tf[n](tr[f"true_m_{n}"])).abs().groupby([tr["noise"], tr["level"], tr["generating"]]).mean().max()
                   for n in ("alpha", "lam", "beta"))
    eg = ends.groupby(["variant", "generating"])["d_aic"].median()
    lam_e = ends.groupby("variant")["lam_median"].median()
    v_main, v_raw, v_drop, v_cens = list(ENDS_VARIANTS)
    rng_ = lambda v: f"{eg[v].abs().min():.0f} to {eg[v].abs().max():.0f}"
    first = []
    if res_clipped is not None:
        _, bc = tables(res_clipped)
        mc = bc[bc["matched"] & (bc["noise"] != WHOLE)]
        trc = res_clipped[(res_clipped["fitted"] == res_clipped["generating"]) & res_clipped["matched"]]
        m6c = trc[(trc["generating"] == "strength-dependent + distortion (M6)") & (trc["noise"] == "Beta")]
        first = [
            f"1. **How the fit treats the ends of the scale decides whether λ can be tested.** The first run clipped every report "
            f"to [0.5%, 99.5%] and used densities. Data from the models without distortion then went to the same model plus λ: "
            f"with the matching noise family and whole-percent answers, AIC picked the generating model in only "
            f"{hits(mc, no_lam)} of datasets, by a median lead of about {-eg[v_main].median():.0f} AIC points for a λ of "
            f"{lam_e[v_main]:.3f}. A Bayesian at a 95% prior who sees the strongest evidence should answer 99%, and whole-percent "
            f"answers clipped at the ends cannot carry that tail. The check below (Beta noise, as-fitted level) shows the "
            f"cause: without rounding λ's lead falls to {rng_(v_raw)} AIC points, and without the 5% and 95% priors to "
            f"{rng_(v_drop)}. Treating a report within {EDGE} points of 0 or 100 as the interval it was rounded from "
            f"(censored) turns it into a loss of {rng_(v_cens)} points, about the 4 that λ's two parameters cost, "
            f"with λ fitted at {lam_e[v_cens]:.3f}. Clipping also shrank the spread of λ under Beta noise (SD of logit λ "
            f"{', '.join(f'{m6c[m6c.level == l].tau_lam.mean():.2f}' for l in LEVELS)} at low, as-fitted and high noise against "
            f"{true_lam_sd:.2f} true). The design has no 97% items: the 5% and 95% priors of this design are enough to cause "
            f"this (plan §3.4 asks only for priors away from 50%; the 5–95% range is from the design-criteria document). The λ estimates from the Study 1b fits used the same clipping and have not been rechecked.",
        ]
    return [
        "## What this shows", "",
        "This simulation is exploratory and sits in autocog; the conditions of the plan's own design simulation (plan §7) are "
        f"Derek's to set. Unless a point says otherwise, results are from the run with censored ends (`recovery.csv`); the first "
        f"run is `recovery_clipped.csv`.", "",
        *first,
        f"{len(first) + 1}. **With whole-percent answers, censored ends and the right noise family, AIC recovers all six models.** "
        f"Over Beta, logit-normal and rising logit-normal noise at all three levels, AIC picks the generating model in "
        f"{share(m_whole['hit'])} of datasets ({hits(m_whole, PLAN_MODELS)}). The worst cell is {SHORT[worst[2]]} under "
        f"{worst[0]} noise at the {worst[1].replace('as fitted', 'as-fitted')} level ({cell.min():.0%}, {round(cell.min() * n_rep)} of {n_rep} datasets, going to M4; with {n_rep} replications a cell's "
        f"share moves in steps of {1 / n_rep:.0%}). The errors that remain add a parameter: M3 data go to "
        f"M4, M4 to M6, M1 to M3. **These shares are for AIC on the marginal likelihood** (people integrated out, 2 points "
        f"per population parameter), **and for the nested pairs the penalty does most of the work.** When the smaller model "
        f"of a nested pair ({', '.join(d_ml)}) generated the data, the larger model's log marginal likelihood is a median "
        f"{min(d_med):.2f} to {max(d_med):.2f} from the smaller one's and higher in {min(d_up):.0%}–{max(d_up):.0%} of datasets. "
        f"The plan compares models by PSIS-LOO (§3.6), which has no fixed penalty and no stated rule for a difference near "
        f"zero, so these recoveries of the simpler model do not carry over to it. The results with large margins do: the "
        f"ends of the scale (point 1) and the wrong noise family (point 4).",
        f"{len(first) + 2}. **Answers heaped on 5 and 10 points bring the false λ back.** The fit takes every answer as rounded to "
        f"the whole percent. With 54% of answers rounded to 5 or 10 points and 3% random answers, data without distortion are "
        f"recovered in {', '.join(f'{rnd_nolam[l]:.0%}' for l in LEVELS)} of datasets at low, as-fitted and high noise; the rest go "
        f"to the same model plus λ. Data with λ are still recovered. Heaping would need its own part of the response model "
        f"(answers as intervals of the width people rounded to) before λ is compared.",
        f"{len(first) + 3}. **The wrong noise family overturns the comparison, whatever its level.** Fitting Beta to logit-normal "
        f"data picks a model with λ in {share(lam_pick(beta_ln))} of datasets (data without distortion included: "
        f"{share(lam_pick(const_nolam))} with constant logit-normal noise). When the noise rises with strength, the Beta fit "
        f"calls {share(rising_m6)} of datasets M6. Which family fits people's answers has to be settled before the models are "
        f"compared; the level of the noise matters much less.",
        f"{len(first) + 4}. **A person's k and λ are measurable; β barely.** Fitting the generating model with the matching noise "
        f"family, mean r² runs from {r2['alpha'].min():.2f} to {r2['alpha'].max():.2f} for k, {r2['lam'].min():.2f} to "
        f"{r2['lam'].max():.2f} for λ and {r2['beta'].min():.2f} to {r2['beta'].max():.2f} for β across noise types and levels "
        f"(low noise best). Strength runs only from 0 to 1.6 here, so there is little room to see the curve of the update.",
        f"{len(first) + 5}. **Population values are recovered.** Fitted medians are within {med_err:.2f} of the true ones "
        f"(natural scale, mean over replications, every condition). With censored ends the SD of logit λ in M6 is "
        f"{lam_sd.min():.2f}–{lam_sd.max():.2f} with the matching noise family (mean over replications) against {true_lam_sd:.2f} "
        f"true. Beta fitted to logit-normal data underestimates it: {lam_sd_wrong.min():.2f}–{lam_sd_wrong.max():.2f}.",
        "", "### The ends of the scale", "",
        f"Beta noise at the as-fitted level, fitted with Beta; {ends['rep'].nunique()} replications of {int(ends['generating'].nunique())} "
        f"generating models without distortion, each fitted as generated and with λ added. A negative AIC difference means "
        f"the model with λ wins (it pays 4 points for its 2 extra parameters).", "",
        "| reports | items | generating | median AIC (with λ − without) | median fitted λ |", "|---|---|---|---|---|",
        *[f"| {v} | {int(g['items'].iloc[0])} | {SHORT[gen]} | {fmt(g['d_aic'].median(), 0)} | {g['lam_median'].median():.3f} |"
          for v in ENDS_VARIANTS for gen in PLUS_LAMBDA for g in [ends[(ends["variant"] == v) & (ends["generating"] == gen)]]],
        "",
    ]


def recovery_tables(res):
    res = res.copy()
    res["d_aic"] = res["aic"] - res.groupby(["generating", "rep", "noise", "level", "fit_family"])["aic"].transform("min")
    best = res[res["d_aic"] == 0][["generating", "rep", "noise", "level", "fit_family", "matched", "fitted"]]
    true_vs = res[res["fitted"] == res["generating"]][["generating", "rep", "noise", "level", "fit_family", "d_aic"]]
    best = best.merge(true_vs.rename(columns={"d_aic": "true_d_aic"}), on=["generating", "rep", "noise", "level", "fit_family"])
    best["hit"] = best["fitted"] == best["generating"]
    return res, best


def fmt(x, nd=2):
    return "" if pd.isna(x) else f"{x:.{nd}f}".replace("-", "−")


def write_markdown(res, path, findings_lines=()):
    res, best = recovery_tables(_ordered(res))
    reps, people = res["rep"].nunique(), int(res["people"].iloc[0])
    gens = list(PLAN_MODELS)
    L = ["# Can M1–M6 be recovered, and under what response noise?", "",
         "Simulated people from each of the analysis plan's six models (§3.1–3.2, stated prior taken as exact; population values "
         f"from the fits to Augenblick Study 1b) answer 30 items built to the plan's §3.4 requirements. Their reports carry one of four "
         f"kinds of noise at three levels. Each dataset ({people} people, {reps} replications per cell) is fitted with all six models "
         "under the matching noise family (where one is fitted) and under the plan's Beta model. Script: "
         "`scripts/recover_conservatism_models.py`; design-simulation fits it borrows from: `scripts/design_conservatism_distortion.py`.", "",
         *findings_lines,
         "## Design", "",
         "Every prior with every strength, one item each (30 items). Evidence points toward the event; by symmetry, at priors below "
         "50% that is evidence against the prior and above 50% evidence with it.", "",
         "| priors | sources right (in 100) | S |", "|---|---|---|",
         f"| {', '.join(f'{p:.0%}' for p in PRIORS)} | {', '.join(f'{100 * a:.0f}' for a in ACCURACY)} | "
         f"{', '.join(f'{np.log(a / (1 - a)):.2f}' for a in ACCURACY)} |", "",
         "## Generating populations (Study 1b fits, Beta noise)", "",
         "| model | k (α) median (SD log) | λ median (SD logit) | β median (SD log) |", "|---|---|---|---|"]
    for name, pop in generating_populations().items():
        cell = lambda n, f: f"{f(pop['m'][n]):.2f} ({pop['tau'][n]:.2f})" if n in pop["m"] else "fixed at 1"
        L.append(f"| {name} | {cell('alpha', np.exp)} | {cell('lam', expit)} | {cell('beta', np.exp)} |")
    L += ["", "Correlations between a person's parameters are 0. Only the noise differs between conditions; the same simulated people "
          "are used in every noise condition.", "",
          "## Noise", "",
          "Levels are set by the SD of a report whose expected value is 50%.", "",
          "| noise | low (SD 0.09) | as fitted (0.135) | high (0.20) | notes |", "|---|---|---|---|---|"]
    notes = {"Beta": "precision φ; the plan's model of record",
             "logit-normal": "SD σ on the logit scale, centred so the model gives the mean report",
             "logit-normal, rising with strength": f"σ at S = 1; σ(S) = σ · max(S, {S_FLOOR})^{RISE_POWER}",
             "Beta, rounded, 3% random": f"φ; then {CONTAMINANT:.0%} of reports uniform, and each report rounded to 1, 5 or 10 points "
                                         f"({', '.join(f'{v:.0%}' for v in STEPS.values())})"}
    for t in NOISE_TYPES:
        sym = "φ" if t.startswith("Beta") else "σ"
        L.append(f"| {t} | " + " | ".join(f"{sym} = {noise_level(t, lv):.2f}" for lv in TARGET_SD) + f" | {notes[t]} |")
    L += ["", "All other reports are rounded to whole percent. The fits take a report within "
          f"{EDGE} points of 0 or 100 as the probability of the interval it was rounded from ([r − 0.5, r + 0.5]%, with [0, 0.5]% and "
          "[99.5, 100]% at the ends) and every other report by its density. They assume whole-percent rounding even where reports "
          "were rounded to 5 or 10 points.", "",
          "## Which model AIC picks", "",
          "Share of datasets in which the generating model has the lowest AIC, and in brackets the median AIC lead of the best rival "
          "over it when it loses (0 when it wins).", "",
          "| noise | level | fitted with | " + " | ".join(SHORT[g] for g in gens) + " |", "|---|---|---|" + "---|" * len(gens)]
    for (t, lv, fam), g in best.groupby(["noise", "level", "fit_family"], sort=False):
        cells = []
        for gen in gens:
            b = g[g["generating"] == gen]
            lead = b.loc[~b["hit"], "true_d_aic"]
            cells.append(f"{b['hit'].mean():.0%}" + (f" ({lead.median():.0f})" if len(lead) else ""))
        L.append(f"| {t} | {lv} | {fam} | " + " | ".join(cells) + " |")
    L += ["", "### What it picks instead", "", "Models chosen, counted over replications, where the generating model was not picked.", "",
          "| noise | level | fitted with | generating | chosen instead |", "|---|---|---|---|---|"]
    miss = best[~best["hit"]].assign(_g=lambda d: d["generating"].map(gens.index)).sort_values("_g", kind="stable")
    miss = _ordered(miss)
    for (t, lv, fam, gen), b in miss.groupby(["noise", "level", "fit_family", "generating"], sort=False):
        L.append(f"| {t} | {lv} | {fam} | {SHORT[gen]} | " + ", ".join(f"{SHORT[k]} × {v}" for k, v in b["fitted"].value_counts().items()) + " |")

    tr = _ordered(res[res["fitted"] == res["generating"]].assign(_g=lambda d: d["generating"].map(gens.index))
                  .sort_values("_g", kind="stable"))
    L += ["", "## How well each person's parameters are recovered", "",
          "Fitting the generating model. r² is the squared correlation between a person's posterior mean and their true value (z "
          "scale), averaged over replications; the reliability of plan §6 is in `recovery.csv`.", "",
          "| noise | level | fitted with | " + " | ".join(f"{SHORT[g]}: {PARAM[n]}" for g in gens[1:] for n in PLAN_MODELS[g]) + " |",
          "|---|---|---|" + "---|" * sum(len(PLAN_MODELS[g]) for g in gens[1:])]
    for (t, lv, fam), g in tr.groupby(["noise", "level", "fit_family"], sort=False):
        cells = [fmt(g.loc[g["generating"] == gen, f"r2_{n}"].mean()) for gen in gens[1:] for n in PLAN_MODELS[gen]]
        L.append(f"| {t} | {lv} | {fam} | " + " | ".join(cells) + " |")

    L += ["", "## Are the population values recovered?", "",
          "Fitting the generating model: the fitted population median against the true one (natural scale), and the fitted spread "
          "against the true one, averaged over replications.", "",
          "| noise | level | fitted with | model | parameter | median: true | fitted | spread: true | fitted |", "|---|---|---|---|---|---|---|---|---|"]
    tf = {"alpha": np.exp, "lam": expit, "beta": np.exp}
    for (t, lv, fam, gen), g in tr.groupby(["noise", "level", "fit_family", "generating"], sort=False):
        for n in PLAN_MODELS[gen]:
            L.append(f"| {t} | {lv} | {fam} | {SHORT[gen]} | {PARAM[n]} | {tf[n](g[f'true_m_{n}'].iloc[0]):.2f} | "
                     f"{tf[n](g[f'm_{n}']).mean():.2f} | {g[f'true_tau_{n}'].iloc[0]:.2f} | {g[f'tau_{n}'].mean():.2f} |")
    path.write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--people", type=int, default=200)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--ends", action="store_true", help="run only the check on the ends of the scale, then rewrite summary.md")
    ap.add_argument("--ends-reps", type=int, default=4)
    ap.add_argument("--fit-ends", choices=ENDS, default="censored",
                    help="how the main run's fits treat reports near 0 and 100 (clipped: the first run)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.ends:
        ends_check(args.ends_reps, args.people, args.seed, args.workers).to_csv(OUT / "ends_check.csv", index=False)
    elif not args.report:
        js = jobs(args.reps, args.people, args.seed, args.fit_ends)
        t0, rows = time.time(), []
        with ProcessPoolExecutor(args.workers) as pool:
            for i, r in enumerate(pool.map(_job, js, chunksize=1)):
                rows.append(r)
                if (i + 1) % 100 == 0:
                    print(f"{i + 1}/{len(js)} fits [{time.time() - t0:.0f}s]", flush=True)
        pd.DataFrame(rows).to_csv(OUT / RUN_FILES[args.fit_ends], index=False)
    res = pd.read_csv(OUT / "recovery.csv")
    ends_path = OUT / "ends_check.csv"
    clipped = OUT / RUN_FILES["clipped"]
    res_clipped = pd.read_csv(clipped) if clipped.exists() and RUN_FILES["clipped"] != "recovery.csv" else None
    write_markdown(res, OUT / "summary.md", findings(res, pd.read_csv(ends_path), res_clipped) if ends_path.exists() else ())
    print("wrote", OUT / "summary.md")


if __name__ == "__main__":
    main()
