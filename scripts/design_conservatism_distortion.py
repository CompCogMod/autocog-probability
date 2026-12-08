"""Design simulation for a test that tells conservatism from distortion (Derek Powell's review of evid-reasoning PR 29).

The generating models are the evid-reasoning analysis plan's M1-M6, with a weight on the prior added, in the
plan's symbols (`docs/conservatism-v-distortion-analysis-plan.md` §3.1-3.2):

    belief         logit pi1 = gamma * logit(prior) + g(ell)              (gamma: weight on the prior)
    update         g(ell) = sign(ell) * k * S^beta, S = |ell|             (beta = 1: one weight, alpha = k; M2, M4)
    report mean    mu = lam * pi1 + (1 - lam) / 2                         (lam: distortion, a pull toward 50%)
    report         y ~ Beta(mu * phi, (1 - mu) * phi), y clipped to [0.005, 0.995]

In the code k is called alpha. There is no lapse and no shortcut component: every report is fitted, as Derek's
decision of 3 December (`2026-12-03--10-02-48--no-contaminant-in-the-response-model.md`) asks. Each person has
their own values of the free parameters (log k, log gamma, logit lam, log beta) ~ independent normals; phi is
one value per dataset.

Steps:
1. Fit every model to the stated-prior datasets the project kept: Augenblick et al. (2025) Study 1a (one-card
   questions; to its full range, S up to 3, and to S <= 1.75) and Study 1b (S up to 1.75). Population values
   come from the marginal likelihood on a grid over each person's parameters (empirical Bayes). Check M4 and M6
   against the reports at each strength, the capped fits out of sample on the stronger trials (the design
   review of 7 December).
2. For each generating population, scale the noise until simulated split-half reliability of k matches the
   observed one.
3. Choose 30-item tests greedily from candidate grids (Fisher information in Study 1b's M6 population), and
   score them and fixed reference designs by simulating people and computing their grid posteriors in each
   population: reliability of each parameter, how strongly the estimates trade off, and what the earlier
   least-squares beta measures.

Writes results/probability_updating/conservatism_distortion/.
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
from scipy.optimize import minimize
from scipy.special import expit, gammaln, logit, logsumexp, polygamma
from scipy.stats import beta as beta_dist
from scipy.stats import norm, spearmanr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.probability_updating.data import COMBINED, load_trials  # noqa: E402

OUT = ROOT / "results" / "probability_updating" / "conservatism_distortion"
PILOT_ITEMS = ROOT / "results" / "probability_updating" / "pilot_items" / "items.csv"
ROBUST_TEST = ROOT / "results" / "probability_updating" / "beta_test" / "selected_test.csv"

Y_CLIP = 0.005
MU_CLIP = 1e-4
PRIOR_CLIP = 1e-6
N_TRIALS = 30
MAX_REPEATS = 2
DESIGN_MAX_S = 1.75   # Study 1b's strongest evidence; Study 1a is also fitted to this range to predict its stronger trials

# alpha is the weight on evidence; with the power beta free it is the plan's k, the weight at S = 1.
NAMES = ("alpha", "gamma", "lam", "beta")
SYMBOL = {"alpha": "α (evidence)", "gamma": "γ (prior)", "lam": "λ (distortion)", "beta": "β (power on strength)"}
FIXED = {"alpha": 1.0, "gamma": 1.0, "lam": 1.0, "beta": 1.0}
FROM_Z = {"alpha": np.exp, "gamma": np.exp, "lam": expit, "beta": np.exp}
RANGE = {"alpha": (np.log(0.02), np.log(20.0)), "gamma": (np.log(0.25), np.log(3.0)), "lam": (-1.0, 7.0),
         "beta": (np.log(0.1), np.log(4.0))}
COARSE = {"alpha": 36, "gamma": 17, "lam": 25, "beta": 21}
FINE = {"alpha": 71, "gamma": 31, "lam": 41, "beta": 41}
# Four free parameters: smaller grids, or one model takes hours.
COARSE4 = {"alpha": 25, "gamma": 11, "lam": 17, "beta": 13}
FINE4 = {"alpha": 41, "gamma": 13, "lam": 25, "beta": 21}


def grid_sizes(free, fine):
    if len(free) <= 3:
        return FINE if fine else COARSE
    return FINE4 if fine else COARSE4


# Sub-models fitted: which parameters vary by person (the rest are fixed at 1).
MODELS = {
    "Bayes (M1)": (),
    "evidence weight (M2)": ("alpha",),
    "distortion (M3)": ("lam",),
    "evidence weight + distortion (M4)": ("alpha", "lam"),
    "strength-dependent (M5)": ("alpha", "beta"),
    "strength-dependent + distortion (M6)": ("alpha", "lam", "beta"),
    "evidence + prior weights": ("alpha", "gamma"),
    "evidence + prior weights + distortion": ("alpha", "gamma", "lam"),
    "M6 + prior weight": ("alpha", "gamma", "lam", "beta"),
}


# --------------------------------------------------------------------------- model

def update(alpha, beta, ell):
    """g(ell) = sign(ell) * alpha * S^beta (the plan's strength-dependent form; beta = 1 is one weight)."""
    return np.sign(ell) * alpha * np.abs(ell) ** beta


def report_mean(alpha, gamma, lam, prior, ell, beta=1.0):
    lp = logit(np.clip(prior, PRIOR_CLIP, 1 - PRIOR_CLIP))
    pi1 = expit(gamma * lp + update(alpha, beta, ell))
    return np.clip(lam * pi1 + (1 - lam) / 2, MU_CLIP, 1 - MU_CLIP)


def beta_terms(mu, phi):
    """log Beta(y; mu phi, (1-mu) phi) = c + a log y + b log(1-y)."""
    a, b = mu * phi, (1 - mu) * phi
    return gammaln(phi) - gammaln(a) - gammaln(b), a - 1, b - 1


def info_mu(mu, phi):
    """Fisher information about the mean of a Beta(mu phi, (1-mu) phi) report."""
    return phi ** 2 * (polygamma(1, mu * phi) + polygamma(1, (1 - mu) * phi))


def mean_gradient(alpha, gamma, lam, prior, ell, beta=1.0):
    """d mu / d (log alpha, log gamma, logit lam, log beta); arrays broadcast, last axis is the parameter."""
    lp = logit(np.clip(prior, PRIOR_CLIP, 1 - PRIOR_CLIP))
    g = update(alpha, beta, ell)
    pi1 = expit(gamma * lp + g)
    slope = lam * pi1 * (1 - pi1)
    s = np.abs(ell)
    log_s = np.log(np.where(s > 0, s, 1.0))
    return np.stack([slope * g, slope * gamma * lp, (pi1 - 0.5) * lam * (1 - lam), slope * g * beta * log_s], axis=-1)


class Grid:
    """Product grid over the free parameters, on the unbounded scale."""

    def __init__(self, free, sizes):
        self.free = tuple(n for n in NAMES if n in free)
        self.axes = {n: np.linspace(*RANGE[n], sizes[n]) for n in self.free}
        if self.free:
            mesh = np.meshgrid(*[self.axes[n] for n in self.free], indexing="ij")
            self.z = {n: m.ravel() for n, m in zip(self.free, mesh)}
            self.size = mesh[0].size
        else:
            self.z, self.size = {}, 1
        self.shape = tuple(len(self.axes[n]) for n in self.free)
        self.val = {n: FROM_Z[n](self.z[n]) if n in self.free else np.full(self.size, FIXED[n]) for n in NAMES}

    def log_prior(self, m, tau):
        """Normal prior on each free axis, normalised over the grid."""
        lw = np.zeros(self.shape)
        for i, n in enumerate(self.free):
            w = norm.logpdf(self.axes[n], m[n], tau[n])
            shape = [1] * len(self.free)
            shape[i] = -1
            lw = lw + (w - logsumexp(w)).reshape(shape)
        return lw.ravel()


@dataclass
class Data:
    """Trials summed by (item, unit): a unit is a person, or a person's half of their trials."""

    prior: np.ndarray
    ell: np.ndarray
    cnt: np.ndarray   # items x units
    sly: np.ndarray
    sl1y: np.ndarray


def aggregate(prior, ell, y, unit, n_units=None):
    pe = np.column_stack([np.round(prior, 9), np.round(ell, 9)])
    uniq, inv = np.unique(pe, axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    n_units = int(unit.max()) + 1 if n_units is None else n_units
    yc = np.clip(y, Y_CLIP, 1 - Y_CLIP)
    out = [np.zeros((len(uniq), n_units)) for _ in range(3)]
    for arr, v in zip(out, (np.ones_like(yc), np.log(yc), np.log1p(-yc))):
        np.add.at(arr, (inv, unit), v)
    return Data(uniq[:, 0], uniq[:, 1], *out)


def loglik(grid, data, phi):
    """Log-likelihood of each unit's reports at each grid cell (cells x units)."""
    v = grid.val
    mu = report_mean(v["alpha"][:, None], v["gamma"][:, None], v["lam"][:, None], data.prior[None], data.ell[None],
                     v["beta"][:, None])
    c, a, b = beta_terms(mu, phi)
    return c @ data.cnt + a @ data.sly + b @ data.sl1y


# --------------------------------------------------------------------------- population fits

START = {"alpha": (np.log(0.7), np.log(0.5)), "gamma": (0.0, np.log(0.3)), "lam": (2.0, 0.0), "beta": (np.log(0.8), np.log(0.3))}


def unpack(x, free):
    m = {n: x[1 + 2 * i] for i, n in enumerate(free)}
    tau = {n: float(np.exp(x[2 + 2 * i])) for i, n in enumerate(free)}
    return float(np.exp(x[0])), m, tau


def fit_population(data, free, sizes=None):
    grid = Grid(free, sizes or grid_sizes(free, fine=False))

    def nll(x):
        phi, m, tau = unpack(x, grid.free)
        if not 0.0 < x[0] < 7.0 or any(not 0.03 < t < 5 for t in tau.values()):
            return 1e12
        if any(not RANGE[n][0] <= m[n] <= RANGE[n][1] for n in grid.free):
            return 1e12
        ll = loglik(grid, data, phi) + grid.log_prior(m, tau)[:, None]
        return -logsumexp(ll, axis=0).sum()

    x = np.array([np.log(10.0)] + [v for n in grid.free for v in START[n]])
    best = None
    for fev in (2000, 800):  # restart once from the optimum
        r = minimize(nll, x, method="Nelder-Mead",
                     options={"maxiter": fev, "maxfev": fev, "xatol": 1e-3, "fatol": 1e-3, "adaptive": True})
        x = r.x
        best = r
    phi, m, tau = unpack(best.x, grid.free)
    return {"phi": phi, "m": m, "tau": tau, "logml": -best.fun, "k": 1 + 2 * len(grid.free)}


def source_trials(max_s=None):
    t = load_trials(COMBINED, datasets=["augenblick2025"])
    one_card = (t["group"] == "augenblick2025/1a") & t["condition"].isin(["single_symmetric", "single_asymmetric"])
    t = t[one_card | (t["group"] == "augenblick2025/1b")]
    if max_s is not None:
        t = t[t["log_lr"].abs() <= max_s + 0.01]
    t = t.copy()
    t["source"] = t["group"].map({"augenblick2025/1a": "Augenblick 1a", "augenblick2025/1b": "Augenblick 1b"})
    t["unit"] = t.groupby("source")["subject_id"].transform(lambda s: pd.factorize(s)[0])
    return t


def _fit_job(args):
    rng_label, source, model, free, prior, ell, y, unit = args
    t0 = time.time()
    r = fit_population(aggregate(prior, ell, y, unit), free)
    r.update(range=rng_label, source=source, model=model, free=free, seconds=round(time.time() - t0))
    return r


def fit_all(sets, pool):
    """Fit every model to every (range label -> trials) set; the four-parameter fits are started first."""
    jobs = []
    for label, t in sets.items():
        for source, d in t.groupby("source"):
            varies = d["prior"].nunique() > 1
            for model, free in MODELS.items():
                if "gamma" in free and not varies:
                    continue  # every prior is 50%: a weight on the prior is not identified
                jobs.append((label, source, model, free, d["prior"].to_numpy(), d["log_lr"].to_numpy(),
                             d["response"].to_numpy(), d["unit"].to_numpy()))
    jobs.sort(key=lambda j: -len(j[3]))
    fits = list(pool.map(_fit_job, jobs))
    for r in fits:
        t = sets[r["range"]]
        d = t[t["source"] == r["source"]]
        r.update(n_trials=len(d), n_people=d["unit"].nunique(), aic=2 * r["k"] - 2 * r["logml"])
    return fits


def pop_from_row(row):
    """A fitted model as a population: its free parameters' means and spreads (z scale) and its noise."""
    free = MODELS[row["model"]]
    return {"source": row["source"], "model": row["model"], "free": free, "phi": row["phi"],
            "m": {n: row[f"m_{n}"] for n in free}, "tau": {n: row[f"tau_{n}"] for n in free}}


def fits_frame(fits):
    rows = []
    for r in fits:
        row = {k: r[k] for k in ("range", "source", "model", "n_people", "n_trials", "k", "logml", "aic", "phi", "seconds")}
        for n in NAMES:
            row[f"m_{n}"] = r["m"].get(n, np.nan)
            row[f"tau_{n}"] = r["tau"].get(n, np.nan)
        rows.append(row)
    f = pd.DataFrame(rows)
    f["d_aic"] = f["aic"] - f.groupby(["range", "source"])["aic"].transform("min")
    return f


def populations(fits, with_gamma, without_gamma, rng_label="full"):
    """Generating populations: each source's fit of `with_gamma`; a source whose priors are all 50% uses its fit of
    `without_gamma` and borrows the prior weight from a source that has it."""
    f = fits[fits["range"] == rng_label]
    donor = f[f["model"] == with_gamma].iloc[0]
    pops = {}
    for source in sorted(f["source"].unique()):
        rows = f[(f["source"] == source) & (f["model"] == with_gamma)]
        if len(rows):
            pop = {**pop_from_row(rows.iloc[0]), "gamma_from": source}
        else:
            pop = pop_from_row(f[(f["source"] == source) & (f["model"] == without_gamma)].iloc[0])
            pop["m"]["gamma"], pop["tau"]["gamma"] = donor["m_gamma"], donor["tau_gamma"]
            pop.update(free=MODELS[with_gamma], gamma_from=donor["source"])
        pop["range"] = rng_label
        pops[source] = pop
    return pops


# --------------------------------------------------------------------------- simulation

def draw_people(pop, n, rng, gamma_fixed=False):
    """Each person's free parameters on the z scale; parameters the model fixes are left out (value 1)."""
    return {k: np.clip(rng.normal(pop["m"][k], pop["tau"][k], n), *RANGE[k])
            for k in pop["free"] if not (gamma_fixed and k == "gamma")}


def values(z, col=True):
    """Parameter values for every name: drawn ones (as columns if col) and FIXED for the rest."""
    return {k: (FROM_Z[k](z[k])[:, None] if col else FROM_Z[k](z[k])) if k in z else FIXED[k] for k in NAMES}


def simulate_reports(z, items, phi, rng):
    v = values(z)
    mu = report_mean(v["alpha"], v["gamma"], v["lam"], items["prior"].to_numpy()[None], items["ell"].to_numpy()[None], v["beta"])
    y = rng.beta(mu * phi, (1 - mu) * phi)
    return np.clip(np.round(y * 100) / 100, Y_CLIP, 1 - Y_CLIP)  # people answer in whole percent


def posterior_summary(grid, data, pop, chunk=200):
    """Posterior mean, variance and correlations of each free parameter, per unit."""
    lp = grid.log_prior(pop["m"], pop["tau"])
    n = data.cnt.shape[1]
    mean = {k: np.empty(n) for k in grid.free}
    var = {k: np.empty(n) for k in grid.free}
    pairs = [(a, b) for i, a in enumerate(grid.free) for b in grid.free[i + 1:]]
    corr = {p: np.empty(n) for p in pairs}
    v = grid.val
    mu = report_mean(v["alpha"][:, None], v["gamma"][:, None], v["lam"][:, None], data.prior[None], data.ell[None],
                     v["beta"][:, None])
    tc, ta, tb = beta_terms(mu, pop["phi"])  # once per call, not per chunk
    for s in range(0, n, chunk):
        sl = slice(s, s + chunk)
        ll = tc @ data.cnt[:, sl] + ta @ data.sly[:, sl] + tb @ data.sl1y[:, sl] + lp[:, None]
        w = np.exp(ll - logsumexp(ll, axis=0))
        for k in grid.free:
            mean[k][sl] = grid.z[k] @ w
            var[k][sl] = (grid.z[k] ** 2) @ w - mean[k][sl] ** 2
        for a, b in pairs:
            cov = (grid.z[a] * grid.z[b]) @ w - mean[a][sl] * mean[b][sl]
            corr[(a, b)][sl] = cov / np.sqrt(np.maximum(var[a][sl] * var[b][sl], 1e-12))
    return mean, var, corr


def prior_var(grid, pop):
    w = np.exp(grid.log_prior(pop["m"], pop["tau"]))
    return {k: w @ grid.z[k] ** 2 - (w @ grid.z[k]) ** 2 for k in grid.free}


def least_squares_beta(items, y):
    """Earlier score: per-person regression of report log-odds on prior log-odds and log LR, no intercept."""
    X = np.column_stack([logit(np.clip(items["prior"].to_numpy(), PRIOR_CLIP, 1 - PRIOR_CLIP)), items["ell"].to_numpy()])
    coef, *_ = np.linalg.lstsq(X, logit(y).T, rcond=None)
    return coef[1]


def evaluate_design(items, pop, n_people, rng, gamma_fixed=False):
    """Simulate people answering the design and score them on the fine grid of the generating model."""
    free = tuple(k for k in pop["free"] if not (gamma_fixed and k == "gamma"))
    grid = Grid(free, grid_sizes(free, fine=True))
    z = draw_people(pop, n_people, rng, gamma_fixed)
    y = simulate_reports(z, items, pop["phi"], rng)
    k = len(items)
    unit = np.repeat(np.arange(n_people), k)
    data = aggregate(np.tile(items["prior"].to_numpy(), n_people), np.tile(items["ell"].to_numpy(), n_people),
                     y.ravel(), unit, n_people)
    mean, var, corr = posterior_summary(grid, data, pop, chunk=200 if len(free) <= 3 else 50)
    pv = prior_var(grid, pop)
    out = {}
    for p in grid.free:
        out[f"rel_{p}"] = 1 - var[p].mean() / pv[p]
        out[f"r2_{p}"] = np.corrcoef(mean[p], z[p])[0, 1] ** 2
    for (a, b), c in corr.items():
        out[f"post_corr_{a}_{b}"] = float(np.mean(c))
        out[f"est_corr_{a}_{b}"] = float(np.corrcoef(mean[a], mean[b])[0, 1])
    b_ls = least_squares_beta(items, y)
    for p in free:
        out[f"ls_beta_vs_{p}"] = spearmanr(b_ls, z[p])[0]
    return out


# --------------------------------------------------------------------------- split-half check

def split_half_alpha(frame, grid, pop, rng, n_splits):
    """Split-half reliability of each person's posterior-mean alpha (Spearman-Brown), over random splits."""
    rs = []
    n = int(frame["unit"].max()) + 1
    for _ in range(n_splits):
        half = frame.groupby("unit")["unit"].transform(lambda s: rng.permutation(len(s)) % 2).to_numpy()
        unit = frame["unit"].to_numpy() * 2 + half
        data = aggregate(frame["prior"].to_numpy(), frame["log_lr"].to_numpy(), frame["response"].to_numpy(), unit, 2 * n)
        mean, _, _ = posterior_summary(grid, data, pop)
        r = spearmanr(mean["alpha"][0::2], mean["alpha"][1::2])[0]
        rs.append(2 * r / (1 + r))
    return np.array(rs)


def simulate_frame(d, pop, rng):
    """The dataset's own trials, answered by people drawn from the population."""
    sim = d.copy()
    z = draw_people(pop, int(d["unit"].max()) + 1, rng)
    u = d["unit"].to_numpy()
    v = {k: (x[u] if isinstance(x, np.ndarray) else x) for k, x in values(z, col=False).items()}
    mu = report_mean(v["alpha"], v["gamma"], v["lam"], d["prior"].to_numpy(), d["log_lr"].to_numpy(), v["beta"])
    y = rng.beta(mu * pop["phi"], (1 - mu) * pop["phi"])
    sim["response"] = np.clip(np.round(y * 100) / 100, Y_CLIP, 1 - Y_CLIP)
    return sim


PHI_SCALES = (1.0, 0.7, 0.5, 0.35, 0.25, 0.18)


def calibrate_scale(sims, target):
    """The phi scale at which simulated split-half first falls to the observed value, interpolated in log scale
    between the two scales that bracket it (simulated split-half is noisy, so not always monotone).
    1 if the fit is already as noisy as people; the smallest scale if even that is too reliable."""
    if sims[0] <= target:
        return 1.0
    for i in range(1, len(sims)):
        if sims[i] <= target:
            x0, x1 = sims[i - 1], sims[i]
            y0, y1 = np.log(PHI_SCALES[i - 1]), np.log(PHI_SCALES[i])
            return float(np.exp(y0 + (target - x0) * (y1 - y0) / (x1 - x0)))
    return PHI_SCALES[-1]


def split_half_check(t, pops, rng, n_splits=10):
    """Observed split-half reliability of alpha against people simulated from each population, with phi scaled down.

    The phi scale at which simulated split-half matches the observed one (interpolated in log scale) is the
    calibrated noise used for the designs.
    """
    rows, scale = [], {}
    for label, pop in pops.items():
        d = t[t["source"] == pop["source"]]
        free = tuple(k for k in pop["free"] if k != "gamma" or d["prior"].nunique() > 1)
        grid = Grid(free, grid_sizes(free, fine=True))
        tpp = len(d) / d["unit"].nunique()
        base = {"population": label, "source": pop["source"], "trials_per_person": tpp}
        obs = split_half_alpha(d, grid, pop, rng, n_splits)
        rows.append({**base, "data": "observed", "phi_scale": np.nan, "split_half_alpha": float(np.median(obs)),
                     "low": float(np.percentile(obs, 10)), "high": float(np.percentile(obs, 90))})
        sims = []
        for c in PHI_SCALES:
            p = {**pop, "phi": pop["phi"] * c}
            rs = split_half_alpha(simulate_frame(d, p, rng), grid, p, rng, n_splits)
            sims.append(float(np.median(rs)))
            rows.append({**base, "data": "simulated from the fit", "phi_scale": c, "split_half_alpha": sims[-1],
                         "low": float(np.percentile(rs, 10)), "high": float(np.percentile(rs, 90))})
        target = float(np.median(obs))
        # simulated split-half falls as phi falls; interpolate log(scale) on it. Already noisier than people: keep phi.
        scale[label] = calibrate_scale(sims, target)
    return pd.DataFrame(rows), scale


# --------------------------------------------------------------------------- item selection

def accuracy_to_ell(acc):
    return np.log(acc / (1 - acc))


def candidate_grid(priors, accuracies):
    rows = []
    for p in priors:
        rows.append({"prior": p, "accuracy": 0.5, "direction": 0})
        for a in accuracies:
            for d in (1, -1):
                rows.append({"prior": p, "accuracy": a, "direction": d})
    c = pd.DataFrame(rows)
    c["ell"] = c["direction"] * accuracy_to_ell(c["accuracy"].clip(0.5, None))
    c.loc[c["direction"] == 0, "ell"] = 0.0
    return c


def item_information(items, people, free, phi):
    """Fisher information about the free parameters (z scale) per person and item: people x items x p x p."""
    v = values(people)
    p, e = items["prior"].to_numpy()[None], items["ell"].to_numpy()[None]
    mu = report_mean(v["alpha"], v["gamma"], v["lam"], p, e, v["beta"])
    g = mean_gradient(v["alpha"], v["gamma"], v["lam"], p, e, v["beta"])[..., [NAMES.index(k) for k in free]]
    return info_mu(mu, phi)[..., None, None] * g[..., :, None] * g[..., None, :]


def fisher_reliability(info_sum, prior_prec, tau2):
    cov = np.linalg.inv(info_sum + prior_prec)
    return 1 - np.diagonal(cov, axis1=-2, axis2=-1).mean(axis=0) / tau2


def greedy_select(cands, pops, objective, rng, n_people=400):
    """Add items one at a time to raise the mean reliability of the `objective` parameters (None: all free ones)
    in the worst-served population."""
    free = next(iter(pops.values()))["free"]
    assert all(p["free"] == free for p in pops.values())
    idx = [free.index(k) for k in (objective or free)]
    infos, precs, taus = [], [], []
    for pop in pops.values():
        people = draw_people(pop, n_people, rng)
        infos.append(item_information(cands, people, free, pop["phi"]))
        tau2 = np.array([pop["tau"][k] ** 2 for k in free])
        precs.append(np.diag(1 / tau2))
        taus.append(tau2)
    sums = [np.zeros((n_people, len(free), len(free))) for _ in pops]
    counts = np.zeros(len(cands), int)
    for _ in range(N_TRIALS):
        score = np.full(len(cands), np.inf)
        for I, S, P, t2 in zip(infos, sums, precs, taus):
            rel = fisher_reliability(S[:, None] + I, P, t2)   # candidates x p
            score = np.minimum(score, rel[..., idx].mean(axis=-1))
        score[counts >= MAX_REPEATS] = -np.inf
        k = int(np.argmax(score))
        counts[k] += 1
        for i, I in enumerate(infos):
            sums[i] = sums[i] + I[:, k]
    return cands.loc[np.repeat(np.arange(len(cands)), counts)].reset_index(drop=True)


def reference_designs():
    pilot = pd.read_csv(PILOT_ITEMS)
    pilot = pilot[pilot["role"] == "score"]
    robust = pd.read_csv(ROBUST_TEST)
    robust = robust[robust["design"] == "robust"]
    robust = robust.loc[robust.index.repeat(robust["times"])]
    balanced = candidate_grid([0.1, 0.3, 0.5, 0.7, 0.9], [0.6, 0.7, 0.8])
    balanced = balanced[balanced["direction"] != 0]
    return {
        "earlier robust test (97% only, priors 10–80%)": pd.DataFrame(
            {"prior": robust["prior"], "accuracy": robust["accuracy"], "ell": robust["log_lr"]}),
        "current pilot list (75–97%, priors 20–80%)": pd.DataFrame(
            {"prior": pilot["prior"], "accuracy": pilot["accuracy"], "ell": pilot["log_lr"]}),
        "balanced: priors 10/30/50/70/90 × 60/70/80% × for/against": balanced[["prior", "accuracy", "ell"]],
    }


P_MID = [.1, .2, .3, .4, .5, .6, .7, .8, .9]
P_WIDE = [.02, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .98]
A80 = [.55, .6, .65, .7, .75, .8]
A97 = A80 + [.85, .9, .95, .97]
SELECTIONS = {
    # name: (priors, accuracies, objective: parameters whose mean reliability is raised; None = all four)
    "selected for k: ≤ 80%": (P_MID, A80, ("alpha",)),
    "selected for k: ≤ 97%": (P_MID, A97, ("alpha",)),
    "selected for k and λ: ≤ 80%": (P_MID, A80, ("alpha", "lam")),
    "selected for k and λ: ≤ 97%": (P_MID, A97, ("alpha", "lam")),
    "selected for k, β and λ: ≤ 80%": (P_MID, A80, ("alpha", "lam", "beta")),
    "selected for k, β and λ: ≤ 97%": (P_MID, A97, ("alpha", "lam", "beta")),
    "selected for all four: ≤ 97%": (P_MID, A97, None),
    "selected for all four: ≤ 97%, priors 2–98%": (P_WIDE, A97, None),
}

# Generating populations: label -> (source, model, range). The first selects the designs.
PRIMARY = "Study 1b, M6 + prior weight"
POPULATIONS = {
    PRIMARY: ("Augenblick 1b", "M6 + prior weight", "full"),
    "Study 1b, M4 + prior weight": ("Augenblick 1b", "evidence + prior weights + distortion", "full"),
    "Study 1a, M6 (γ from 1b)": ("Augenblick 1a", "strength-dependent + distortion (M6)", f"S ≤ {DESIGN_MAX_S}"),
}


def build_populations(fits):
    pops = {}
    for label, (source, model, rng_label) in POPULATIONS.items():
        row = fits[(fits["source"] == source) & (fits["model"] == model) & (fits["range"] == rng_label)].iloc[0]
        pop = {**pop_from_row(row), "range": rng_label, "gamma_from": source}
        if "gamma" not in pop["free"]:
            donor = fits[(fits["model"] == "M6 + prior weight")].iloc[0]
            pop["m"]["gamma"], pop["tau"]["gamma"] = donor["m_gamma"], donor["tau_gamma"]
            pop.update(free=MODELS["M6 + prior weight"], gamma_from=donor["source"])
        pops[label] = pop
    return pops


def describe(items):
    s = items["ell"].abs()
    return {"trials": len(items), "priors": f"{items['prior'].min():.0%}–{items['prior'].max():.0%}",
            "at 50% prior": int((items["prior"] == 0.5).sum()), "uninformative": int((s == 0).sum()),
            "median S": round(float(s.median()), 2), "max S": round(float(s.max()), 2)}


def _eval_job(args):
    name, items, label, pop, n_people, seed, gamma_fixed = args
    t0 = time.time()
    r = evaluate_design(items, pop, n_people, np.random.default_rng(seed), gamma_fixed)
    r.update(design=name, population=label, gamma=("fixed at 1" if gamma_fixed else "estimated"), seconds=round(time.time() - t0))
    return r


# --------------------------------------------------------------------------- power

def n_for_r(r, power=0.8, alpha=0.05):
    za, zb = norm.ppf(1 - alpha / 2), norm.ppf(power)
    return int(np.ceil(((za + zb) / np.arctanh(r)) ** 2 + 3))


# --------------------------------------------------------------------------- write-up

def fmt(x, nd=2):
    return "" if pd.isna(x) else f"{x:.{nd}f}".replace("-", "−")


def findings(fits, pops, by_s, check, scale, designs, evals, pc):
    """The main results, with their numbers read from the tables below."""
    M4, M6, G4, G6 = ("evidence weight + distortion (M4)", "strength-dependent + distortion (M6)",
                      "evidence + prior weights + distortion", "M6 + prior weight")
    cap = f"S ≤ {DESIGN_MAX_S}"
    F = fits.set_index(["source", "range", "model"])
    daic = lambda src, rng, worse, better: F.loc[(src, rng, worse), "aic"] - F.loc[(src, rng, better), "aic"]
    beta_med = lambda src, rng, m: np.exp(F.loc[(src, rng, m), "m_beta"])
    k_med = lambda src, rng, m: np.exp(F.loc[(src, rng, m), "m_alpha"])
    s_star = lambda src, rng, m: k_med(src, rng, m) ** (1 / (1 - beta_med(src, rng, m)))
    acc = lambda S: 100 / (1 + np.exp(-S))
    st = by_s[(by_s["source"] == "Augenblick 1a") & (by_s["fit"] == cap)]
    top = st["S_low"].max()
    at = lambda m: st[(st["model"] == m) & (st["S_low"] == top)].iloc[0]
    s6, s4 = at(M6), at(M4)
    e = evals[(evals["population"] == PRIMARY) & (evals["gamma"] == "estimated")].set_index("design")
    e4 = evals[(evals["population"] == "Study 1b, M4 + prior weight")].set_index("design")
    r = lambda d, c="rel_alpha": fmt(e.loc[d, c])
    old, pilot = "earlier robust test (97% only, priors 10–80%)", "current pilot list (75–97%, priors 20–80%)"
    k80, k97 = "selected for k: ≤ 80%", "selected for k: ≤ 97%"
    kl80, kl97 = "selected for k and λ: ≤ 80%", "selected for k and λ: ≤ 97%"
    kbl80, kbl97 = "selected for k, β and λ: ≤ 80%", "selected for k, β and λ: ≤ 97%"
    all4, all4w = "selected for all four: ≤ 97%", "selected for all four: ≤ 97%, priors 2–98%"
    n97 = lambda d: int((designs[d]["accuracy"] >= 0.95).sum())
    p1 = pc[(pc["population"] == PRIMARY) & (pc["source"] == "Augenblick 1b")].sort_values("S_low").iloc[-1]
    pd97 = pc[(pc["population"] == PRIMARY) & (pc["source"] == "design")].set_index("design")
    return [
        "## What this shows", "",
        "1. **The strength-dependent model fits better than one weight, in both studies.** With distortion in both, M6 beats M4 by "
        f"{daic('Augenblick 1a', cap, M4, M6):.0f} AIC in Study 1a (S ≤ {DESIGN_MAX_S}), {daic('Augenblick 1a', 'full', M4, M6):.0f} over "
        f"Study 1a's full range, and {daic('Augenblick 1b', 'full', G4, G6):.0f} in Study 1b (both with the prior weight). The median "
        f"power on strength is β = {fmt(beta_med('Augenblick 1a', cap, M6))} (1a, S ≤ {DESIGN_MAX_S}), "
        f"{fmt(beta_med('Augenblick 1a', 'full', M6))} (1a, full range) and {fmt(beta_med('Augenblick 1b', 'full', G6))} (1b); "
        "Augenblick et al. report 0.76 for Study 1a. So the median person over-infers from evidence weaker than about "
        f"S = {fmt(s_star('Augenblick 1b', 'full', G6))} in 1b (a source right {acc(s_star('Augenblick 1b', 'full', G6)):.0f} times in 100) "
        "and under-infers from stronger evidence, and distortion still pulls the report toward 50% on top of that "
        f"(median λ {fmt(expit(F.loc[('Augenblick 1b', 'full', G6), 'm_lam']))} in 1b).",
        "2. **M6 predicts the strong trials that M4 missed.** Fitted to Study 1a's trials with S ≤ "
        f"{DESIGN_MAX_S} and asked about each person's stronger trials, at S = {fmt(top)} M6 expects a mean report of "
        f"{s6['pred_mean']:.2f} with {s6['pred_97']:.1%} of answers at 97% or more; people give {s6['obs_mean']:.2f} and "
        f"{s6['obs_97']:.1%}. M4 expected {s4['pred_mean']:.2f} and {s4['pred_97']:.1%}. Within Study 1b, M6 also removes M4's "
        "under-prediction of updates on weak evidence (table below).",
        "3. **Study 1a's people are not described by normal spreads, so the designs are chosen and scored in Study 1b.** In both "
        "M6 fits to Study 1a the spread of λ goes to the upper bound of the search and the spread of β to the lower one (list below the "
        "fits): the model describes the average answer well but not how people differ. The Study 1a population is shown for "
        "comparison only. "
        f"Study 1b's M6 population needs its noise scaled by {fmt(scale[PRIMARY])} to match the observed split-half of k.",
        "4. **For k, 97% items are not needed and a test of only 97% items is the worst. For λ and β, strong items help in the "
        "simulation, but that gain may come from the noise model rather than from people.** In the "
        f"Study 1b M6 population, k's reliability is {r(old)} for the earlier 97%-only test, {r(pilot)} for the current pilot list, "
        f"{r(k80)} for items capped at 80% chosen for k, and {r(k97)} when 97% items are allowed. Allowing strong items raises λ "
        f"({r(kl80, 'rel_lam')} → {r(kl97, 'rel_lam')} for designs chosen for k and λ) and β ({r(kbl80, 'rel_beta')} → "
        f"{r(kbl97, 'rel_beta')} for designs chosen for k, β and λ), and the selection then mixes them with weak items "
        f"({n97(kbl97)} of 30 items at 95% or more, the rest mostly at 60–75%). But this population does not answer strong items as "
        f"people do. On Study 1b's strongest trials (S = {p1['S_high']:.2f}) it gives {p1['pop_97_scored']:.0%} of answers at 97% or "
        f"more at the noise designs are scored with ({p1['pop_97_fitted']:.1%} at the fitted noise); people give {p1['obs_97']:.1%}. "
        f"On the 97% items of the design chosen for k, β and λ it gives {pd97.loc[kbl97, 'pop_97_scored']:.0%}, and no data reach "
        "those items (table \"Do the populations answer like people at the top of the scale?\"). With constant Beta noise an answer "
        "near the top has little spread, so strong items look precise about λ and β; the simulation does not show that the test "
        "needs 95–97% items for them. The conclusion for k does not rest on this: the 97%-only test is already the worst for k, and "
        "it would only fall further if strong items carry less information than the model gives them.",
        "5. **Each person's power on strength is barely measurable in 30 items.** β's best reliability is "
        f"{fmt(e['rel_beta'].max())}, from designs that mix weak and strong evidence; with items capped at 80% it is at most "
        f"{fmt(e.loc[[k80, kl80, kbl80], 'rel_beta'].max())}. Where strong items enter, k and β trade off in each person's posterior "
        f"(correlation {fmt(e.loc[kbl97, 'post_corr_alpha_beta'])} for the design chosen for k, β and λ).",
        f"6. **The prior weight reaches a reliability of {fmt(e.loc[all4, 'rel_gamma'])} in a test chosen for all four parameters**, and priors of 2–98% add little "
        f"({fmt(e.loc[all4w, 'rel_gamma'])}). Study 1b's priors are 25–50%, so the wide-prior figure rests on the model outside its data. "
        "People whose prior weight really is 1, scored with the stated prior taken as exact, give k a reliability "
        f"{fmt((evals[(evals['population'] == PRIMARY) & (evals['gamma'] == 'fixed at 1')].set_index('design')['rel_alpha'] - e['rel_alpha']).min())}"
        f" to {fmt((evals[(evals['population'] == PRIMARY) & (evals['gamma'] == 'fixed at 1')].set_index('design')['rel_alpha'] - e['rel_alpha']).max())}"
        " higher (a different simulated population, not a different score).",
        "7. **The earlier least-squares β mixes k with distortion and, on strong items, with the power.** On the 97%-only test it "
        f"correlates {r(old, 'ls_beta_vs_alpha')} with a simulated person's true k, {r(old, 'ls_beta_vs_lam')} with λ and "
        f"{r(old, 'ls_beta_vs_beta')} with β; on the items capped at 80% chosen for k, {r(k80, 'ls_beta_vs_alpha')}, "
        f"{r(k80, 'ls_beta_vs_lam')} and {r(k80, 'ls_beta_vs_beta')}.",
        "8. **The ranking of designs for k is much the same under M4.** In the Study 1b M4 population k's reliability is "
        f"{fmt(e4.loc[old, 'rel_alpha'])} for the 97%-only test, {fmt(e4.loc[pilot, 'rel_alpha'])} for the pilot list and "
        f"{fmt(e4.loc[k80, 'rel_alpha'])} for the items capped at 80% that were chosen for k under M6.", "",
        "Limits: two datasets from one paper; constant Beta noise, which in the Study 1b populations puts too many answers at the "
        "top of the scale (point 4); a person's parameters assumed uncorrelated; four-parameter models fitted "
        "on a coarser grid; the earlier one-weight version of this file (with its review) is in the repository history.", "",
    ]


PARAM_LABEL = {"alpha": "k (α in M2/M4)", "gamma": "γ", "lam": "λ", "beta": "β"}
CHECKED = ["evidence weight + distortion (M4)", "strength-dependent + distortion (M6)",
           "evidence + prior weights + distortion", "M6 + prior weight"]


def bound_notes(fits):
    """Spreads the fits pushed to the bounds of the search (0.03 and 5)."""
    out = []
    for r in fits.itertuples():
        hit = [f"SD of {PARAM_LABEL[n]} {getattr(r, f'tau_{n}'):.2f}" for n in NAMES
               if not pd.isna(getattr(r, f"tau_{n}")) and (getattr(r, f"tau_{n}") > 4.9 or getattr(r, f"tau_{n}") < 0.035)]
        if hit:
            out.append(f"- {r.source}, {r.range}, {r.model}: " + ", ".join(hit))
    return out


def write_markdown(fits, pops, by_s, check, scale, designs, evals, pc, path):
    L = ["# A test that separates conservatism from distortion: design simulation", "",
         "Answers Derek Powell's review of evid-reasoning PR 29 (7 December 2026): items selected with the analysis plan's own response "
         "model, with no lapse or shortcut component, and per-person recovery and trade-offs reported for each design. The strength-dependent "
         "update (the plan's M5/M6) was added on 8 December, after the design review found that the one-weight model (M4) does not hold "
         "at strong evidence. Script: `scripts/design_conservatism_distortion.py`; tests: `tests/test_conservatism_distortion.py`.", "",
         *findings(fits, pops, by_s, check, scale, designs, evals, pc),
         "## Model", "",
         "Symbols as in the analysis plan (`docs/conservatism-v-distortion-analysis-plan.md` §3.1–3.2 in evid-reasoning), with a weight on "
         "the prior γ added:", "",
         "- belief: logit π₁ = γ · logit(prior) + g(ℓ), where ℓ is the signed log likelihood ratio and S = |ℓ|;",
         "- update: g(ℓ) = sign(ℓ) · k · S^β. With β = 1 this is the one-weight form, g = α · ℓ with α = k (M2, M4); with β free it is "
         "the strength-dependent form (M5, M6), where k is the weight on evidence of strength 1 and the weight on evidence of strength S is "
         "k · S^(β − 1);",
         "- expected report: μ = λ · π₁ + (1 − λ) / 2;",
         "- report: Beta(μφ, (1 − μ)φ), reports clipped to [0.5%, 99.5%]. Simulated reports are rounded to whole percent.", "",
         "Every report is fitted: there is no lapse, no repeat-the-prior, evidence-only or 50% component. Each person has their own "
         "values of the parameters a model leaves free (log k, log γ, logit λ, log β), drawn from independent normals; φ is one value per "
         "dataset. In tables, k is reported in the column for the weight on evidence, so for M2 and M4 it is α.", "",
         "Strength in this file is S = |log likelihood ratio|. One signal from a source right a times in 100 has S = ln(a / (100 − a)):", "",
         "| source right | likelihood ratio | S |", "|---|---|---|"]
    for a in (55, 60, 65, 70, 75, 80, 85, 90, 95, 97):
        L.append(f"| {a} in 100 | {a / (100 - a):.2f} | {np.log(a / (100 - a)):.2f} |")

    L += ["", "## Which model the data support, with no lapse", "",
          "Data: Augenblick, Lazarus & Thaler (2025) Study 1a (one-card questions, symmetric and asymmetric decks; prior always 50%; S up to "
          "3.00) and Study 1b (priors 25%, 33%, 50%; S up to 1.75). These are the stated-prior datasets the project kept and has not stopped: "
          "Enke & Graeber and Hill were stopped on 7 December, and Buser, Dickinson and Powell use the person's own previous report as the "
          f"prior, which under this model is itself distorted. Two datasets from one paper is a narrow base. Study 1a is fitted twice: to its "
          f"full range, and to S ≤ {DESIGN_MAX_S} so that its stronger trials can be predicted out of sample. A weight on the prior is not fitted "
          "where every prior is 50%.", "",
          "Per-person parameters marginalised on a grid (four-parameter models on a coarser grid); AIC counts the population parameters; ΔAIC "
          "within each dataset and range.", "",
          "| dataset | range | model | people | trials | ΔAIC | φ | k median (SD log) | γ median (SD log) | λ median (SD logit) | β median (SD log) |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in fits.sort_values(["source", "range", "d_aic"]).iterrows():
        cell = lambda n, f: "" if pd.isna(r[f"m_{n}"]) else f"{f(r[f'm_{n}']):.2f} ({r[f'tau_{n}']:.2f})"
        L.append(f"| {r['source']} | {r['range']} | {r['model']} | {r['n_people']} | {r['n_trials']} | {r['d_aic']:.0f} | {r['phi']:.1f} | "
                 f"{cell('alpha', np.exp)} | {cell('gamma', np.exp)} | {cell('lam', expit)} | {cell('beta', np.exp)} |")
    notes = bound_notes(fits)
    if notes:
        L += ["", "Spreads at the bounds of the search (0.03 and 5.00), a sign that a normal spread does not describe the people in that "
              "parameter; such a fit can describe the average answer but not stand in as a population of individuals:", "", *notes]

    L += ["", "## Does the fit hold at strong evidence?", "",
          "Reports by evidence strength, folded so the evidence points toward H. Predicted: each trial's expectation under its person's "
          f"posterior at the fitted noise. For fits to S ≤ {DESIGN_MAX_S}, the stronger trials are predicted from each person's weaker trials "
          "alone (out of sample: \"in the fit\" says no). No dataset here reaches the 97% items (S = 3.48).", "",
          "| dataset | fit range | model | S | in the fit | trials | mean report: observed | predicted | reports of 97% or more: observed | predicted |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in by_s.sort_values(["source", "fit", "model", "S_low"]).itertuples():
        L.append(f"| {r.source} | {r.fit} | {r.model} | {r.S_low:.2f}–{r.S_high:.2f} | {'yes' if r.within_fit else 'no'} | {r.trials} | "
                 f"{r.obs_mean:.3f} | {r.pred_mean:.3f} | {r.obs_97:.1%} | {r.pred_97:.1%} |")

    L += ["", "## Do the populations answer like people at the top of the scale?", "",
          "Share of reports at 97% or more, by evidence strength (folded toward H), from new people drawn from each generating population "
          "on its dataset's trials, at the fitted noise and at the calibrated noise every design is scored with (\"Is the fitted model as "
          "noisy as people are?\", below). Unlike the table above, these are not predictions for the same people from their own answers. "
          "The last rows give the share on each design's items at 95% or more, which no dataset here reaches.", "",
          "| population | data | S | trials | observed | population, fitted noise | population, scored noise |", "|---|---|---|---|---|---|---|"]
    for r in pc[pc["source"] != "design"].itertuples():
        L.append(f"| {r.population} | {r.source} | {r.S_low:.2f}–{r.S_high:.2f} | {r.trials} | {r.obs_97:.1%} | {r.pop_97_fitted:.1%} | "
                 f"{r.pop_97_scored:.1%} |")
    for r in pc[pc["source"] == "design"].itertuples():
        L.append(f"| {r.population} | {r.design}: items at 95% or more | {r.S_low:.2f}–{r.S_high:.2f} | {r.trials} | | "
                 f"{r.pop_97_fitted:.1%} | {r.pop_97_scored:.1%} |")

    L += ["", "## Generating populations", "",
          f"Designs are selected for, and scored first in, **{PRIMARY}**. The other two are shown for comparison: the same study under "
          "the one-weight model, and Study 1a, whose fitted spreads hit the bounds of the search (above), so its reliabilities say little "
          "about individual differences.", "",
          "| population | dataset | fit range | k median (SD log) | γ median (SD log) | λ median (SD logit) | β median (SD log) | φ | noise scale |",
          "|---|---|---|---|---|---|---|---|---|"]
    for label, pop in pops.items():
        cell = lambda n, f: f"{f(pop['m'][n]):.2f} ({pop['tau'][n]:.2f})" if n in pop["m"] else ""
        g = cell("gamma", np.exp) + ("" if pop["gamma_from"] == pop["source"] else f", from {pop['gamma_from']}")
        L.append(f"| {label} | {pop['source']} | {pop['range']} | {cell('alpha', np.exp)} | {g} | {cell('lam', expit)} | "
                 f"{cell('beta', np.exp)} | {pop['phi']:.1f} | × {fmt(scale[label])} |")
    L += ["", "Correlations between a person's parameters are assumed 0. In the M4 population β is 1 for everyone.", "",
          "## Is the fitted model as noisy as people are?", "",
          "Split-half reliability of each person's k (posterior mean, Spearman–Brown, median of 10 random splits) in the real data and in "
          "people simulated from the population on the same trials, with φ scaled down. The noise scale above is where the two match "
          "(1 if the fit is already noisier than people). Every design is scored at that noise.", "",
          "| population | trials per person | data | φ × | split-half k (10th–90th percentile) |", "|---|---|---|---|---|"]
    for _, r in check.iterrows():
        L.append(f"| {r['population']} | {r['trials_per_person']:.0f} | {r['data']} | {fmt(r['phi_scale'])} | "
                 f"{fmt(r['split_half_alpha'])} ({fmt(r['low'])}–{fmt(r['high'])}) |")

    L += ["", "## Designs", "",
          f"Selected designs were built from a candidate grid one item at a time (each item at most twice), choosing the item that most raises "
          f"the mean Fisher-information reliability of the named parameters in {PRIMARY}. Every design was then scored by simulating 1,000 "
          "people per population and computing each person's grid posterior.", "",
          "| design | priors | at 50% | uninformative | median S | max S |", "|---|---|---|---|---|---|"]
    for name, items in designs.items():
        d = describe(items)
        L.append(f"| {name} | {d['priors']} | {d['at 50% prior']} | {d['uninformative']} | {d['median S']} | {d['max S']} |")

    e0 = evals[(evals["population"] == PRIMARY) & (evals["gamma"] == "estimated")].set_index("design")
    e1 = evals[(evals["population"] == PRIMARY) & (evals["gamma"] == "fixed at 1")].set_index("design")
    L += ["", f"### Reliability of each person's parameters (30 trials, {PRIMARY})", "",
          "Reliability = 1 − mean posterior variance / population variance, at the calibrated noise. \"k, γ fixed\" scores people whose "
          "prior weight really is 1 with the stated prior taken as exact (a different simulated population, not a different score). "
          "\"n for r = .5\" is the number of people needed to detect a true correlation of 0.5 between k in two blocks of this design "
          "(two-sided 5%, power 0.8), with the observed correlation attenuated by k's reliability.", "",
          "| design | k | β | λ | γ | k, γ fixed | n for r = .5 (k) |", "|---|---|---|---|---|---|---|"]
    for name in designs:
        r, r1 = e0.loc[name], e1.loc[name]
        L.append(f"| {name} | {fmt(r['rel_alpha'])} | {fmt(r['rel_beta'])} | {fmt(r['rel_lam'])} | {fmt(r['rel_gamma'])} | "
                 f"{fmt(r1['rel_alpha'])} | {n_for_r(0.5 * r['rel_alpha']) if r['rel_alpha'] > 0 else ''} |")
    others = [lab for lab in pops if lab != PRIMARY]
    L += ["", "### The same designs in the comparison populations", "",
          "| design | " + " | ".join(f"{lab}: k | λ | β" for lab in others) + " |", "|---|" + "---|---|---|" * len(others)]
    for name in designs:
        cells = []
        for lab in others:
            r = evals[(evals["population"] == lab) & (evals["gamma"] == "estimated") & (evals["design"] == name)].iloc[0]
            cells += [fmt(r["rel_alpha"]), fmt(r["rel_lam"]), fmt(r.get("rel_beta", np.nan))]
        L.append(f"| {name} | " + " | ".join(cells) + " |")

    L += ["", f"### How strongly the estimates trade off, and what the earlier score measured ({PRIMARY})", "",
          "Posterior correlation: the mean, across people, of the correlation between two parameters in one person's posterior (0 means "
          "the design separates them). Least-squares β is the earlier score (regression of report log-odds on prior log-odds and ℓ, no "
          "intercept); the last three columns are its rank correlations, across simulated people, with their true k, β and λ.", "",
          "| design | posterior corr k–λ | k–β | β–λ | k–γ | least-squares β with true k | with true β | with true λ |",
          "|---|---|---|---|---|---|---|---|"]
    for name in designs:
        r = e0.loc[name]
        L.append(f"| {name} | {fmt(r['post_corr_alpha_lam'])} | {fmt(r['post_corr_alpha_beta'])} | {fmt(r['post_corr_lam_beta'])} | "
                 f"{fmt(r['post_corr_alpha_gamma'])} | {fmt(r['ls_beta_vs_alpha'])} | {fmt(r['ls_beta_vs_beta'])} | {fmt(r['ls_beta_vs_lam'])} |")
    L += ["", "### The selected items", ""]
    for name, items in designs.items():
        if not name.startswith("selected"):
            continue
        g = items.groupby(["prior", "accuracy"]).size().reset_index(name="n")
        cells = ", ".join(f"{p:.0%}/{'none' if a == 0.5 else f'{a:.0%}'}×{n}" for p, a, n in g.itertuples(index=False))
        L.append(f"- **{name}** (prior/source accuracy × trials, for and against pooled): {cells}")
    path.write_text("\n".join(L) + "\n")


# --------------------------------------------------------------------------- main

# --------------------------------------------------------------------------- fit by strength

S_BINS = [-0.01, 0.26, 0.55, 1.1, 1.6, 1.76, 2.1, 2.6, 3.1]  # 1.76 splits the capped range from beyond it


def fit_by_strength(t_fit, t_pred, pop, label, chunk=100):
    """Does a fitted model reproduce the reports at each evidence strength?

    Each person's posterior comes from their trials in t_fit; predictions are for their trials in t_pred, so
    trials stronger than the fit's range are predicted out of sample. Reports are folded so the evidence points
    toward H. Each trial's prediction is its person's posterior expectation (fitted noise) of the mean report
    and of the chance of answering 97% or more.
    """
    source = pop["source"]
    df = t_fit[t_fit["source"] == source]
    grid = Grid(pop["free"], grid_sizes(pop["free"], fine=True))
    n = int(df["unit"].max()) + 1
    data = aggregate(df["prior"].to_numpy(), df["log_lr"].to_numpy(), df["response"].to_numpy(), df["unit"].to_numpy(), n)
    code = df.drop_duplicates("subject_id").set_index("subject_id")["unit"]
    d = t_pred[(t_pred["source"] == source) & t_pred["subject_id"].isin(code.index)]
    unit_of = code.loc[d["subject_id"]].to_numpy()
    neg = d["log_lr"].to_numpy() < 0
    prior_f = np.where(neg, 1 - d["prior"].to_numpy(), d["prior"].to_numpy())
    ell_f = np.abs(d["log_lr"].to_numpy())
    y_f = np.where(neg, 1 - d["response"].to_numpy(), d["response"].to_numpy())
    items, inv = np.unique(np.column_stack([np.round(prior_f, 9), np.round(ell_f, 9)]), axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    v = grid.val
    mu = report_mean(v["alpha"][:, None], v["gamma"][:, None], v["lam"][:, None], items[None, :, 0], items[None, :, 1],
                     v["beta"][:, None])
    hi = beta_dist.sf(0.965, mu * pop["phi"], (1 - mu) * pop["phi"])
    lp = grid.log_prior(pop["m"], pop["tau"])
    pm, ph = np.empty((n, len(items))), np.empty((n, len(items)))
    for s in range(0, n, chunk):
        sl = slice(s, s + chunk)
        sub = Data(data.prior, data.ell, data.cnt[:, sl], data.sly[:, sl], data.sl1y[:, sl])
        ll = loglik(grid, sub, pop["phi"]) + lp[:, None]
        w = np.exp(ll - logsumexp(ll, axis=0))
        pm[sl], ph[sl] = w.T @ mu, w.T @ hi
    f = pd.DataFrame({"S": ell_f, "obs_mean": y_f, "pred_mean": pm[unit_of, inv], "obs_97": (y_f >= 0.965).astype(float),
                      "pred_97": ph[unit_of, inv]})
    f["bin"] = pd.cut(f["S"], S_BINS)
    max_fit = df["log_lr"].abs().max() + 0.01
    rows = []
    for _, g in f.groupby("bin", observed=True):
        rows.append({"fit": label, "model": pop["model"], "source": source, "within_fit": g["S"].max() <= max_fit,
                     "S_low": g["S"].min(), "S_high": g["S"].max(), "trials": len(g),
                     **{c: g[c].mean() for c in ("obs_mean", "pred_mean", "obs_97", "pred_97")}})
    return pd.DataFrame(rows)


def population_strength_check(t_full, pops, scale, designs=None, n_people=20000, seed=7):
    """Share of reports at 97% or more that each generating population produces, by strength, against people.

    Unlike fit_by_strength, these are draws from the population (new simulated people on the dataset's trials), at
    the fitted noise and at the calibrated noise that designs are scored with. Rows with source "design" give the
    shares on the 97% items of each design that has them (no observed value).
    """
    rows = []
    for label, pop in pops.items():
        z = draw_people(pop, n_people, np.random.default_rng(seed))
        v = values(z)

        def share(prior, ell, phi):
            mu = report_mean(v["alpha"], v["gamma"], v["lam"], prior[None], ell[None], v["beta"])
            return beta_dist.sf(0.965, mu * phi, (1 - mu) * phi).mean(axis=0)

        d = t_full[t_full["source"] == pop["source"]]
        neg = d["log_lr"].to_numpy() < 0
        f = pd.DataFrame({"prior": np.where(neg, 1 - d["prior"], d["prior"]), "S": np.abs(d["log_lr"].to_numpy()),
                          "obs_97": (np.where(neg, 1 - d["response"], d["response"]) >= 0.965).astype(float)})
        items = f.groupby(["prior", "S"]).size().reset_index(name="n")
        for col, phi in (("pop_97_fitted", pop["phi"]), ("pop_97_scored", pop["phi"] * scale[label])):
            items[col] = share(items["prior"].to_numpy(), items["S"].to_numpy(), phi)
        f = f.merge(items, on=["prior", "S"])
        f["bin"] = pd.cut(f["S"], S_BINS)
        for _, g in f.groupby("bin", observed=True):
            rows.append({"population": label, "source": pop["source"], "S_low": g["S"].min(), "S_high": g["S"].max(),
                         "trials": len(g), **{c: g[c].mean() for c in ("obs_97", "pop_97_fitted", "pop_97_scored")}})
        for name, it in (designs or {}).items():
            strong = it[it["accuracy"] >= 0.95]
            if len(strong) == 0:
                continue
            p = np.where(strong["ell"] < 0, 1 - strong["prior"], strong["prior"])
            s = np.abs(strong["ell"].to_numpy())
            rows.append({"population": label, "source": "design", "design": name, "S_low": s.min(), "S_high": s.max(),
                         "trials": len(strong), "obs_97": np.nan, "pop_97_fitted": share(p, s, pop["phi"]).mean(),
                         "pop_97_scored": share(p, s, pop["phi"] * scale[label]).mean()})
    return pd.DataFrame(rows)


def strength_checks(fits, sets, t_full):
    rows = []
    for _, r in fits[fits["model"].isin(CHECKED)].iterrows():
        rows.append(fit_by_strength(sets[r["range"]], t_full, pop_from_row(r), r["range"]))
    return pd.concat(rows, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--people", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--report", action="store_true", help="rewrite summary.md from the saved CSVs")
    ap.add_argument("--reuse-fits", action="store_true", help="read the population fits and strength checks instead of refitting")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.report:
        fits = pd.read_csv(OUT / "population_fits.csv")
        dz = pd.read_csv(OUT / "designs.csv")
        designs = {n: d.drop(columns="design").reset_index(drop=True) for n, d in dz.groupby("design", sort=False)}
        scale = pd.read_csv(OUT / "phi_scale.csv", index_col="population")["phi_scale"].to_dict()
        pops = build_populations(fits)
        pc = population_strength_check(source_trials(), pops, scale, designs)
        pc.to_csv(OUT / "population_strength_check.csv", index=False)
        write_markdown(fits, pops, pd.read_csv(OUT / "fit_by_strength.csv"),
                       pd.read_csv(OUT / "split_half_check.csv"), scale, designs, pd.read_csv(OUT / "design_reliability.csv"),
                       pc, OUT / "summary.md")
        return
    rng = np.random.default_rng(args.seed)
    t_full, t_cap = source_trials(), source_trials(DESIGN_MAX_S)
    sets = {"full": t_full, f"S ≤ {DESIGN_MAX_S}": t_cap[t_cap["source"] == "Augenblick 1a"]}
    cols = ["range", "source", "model", "d_aic", "phi", "m_alpha", "tau_alpha", "m_gamma", "tau_gamma", "m_lam", "tau_lam",
            "m_beta", "tau_beta", "seconds"]
    with ProcessPoolExecutor(args.workers) as pool:
        t0 = time.time()
        if args.reuse_fits:
            fits, by_s = pd.read_csv(OUT / "population_fits.csv"), pd.read_csv(OUT / "fit_by_strength.csv")
        else:
            fits = fits_frame(fit_all(sets, pool)).sort_values(["source", "range", "d_aic"])
            fits.to_csv(OUT / "population_fits.csv", index=False)
            print(fits[cols].round(3).to_string(), f"\n[{time.time() - t0:.0f}s]", flush=True)
            by_s = strength_checks(fits, sets, t_full)
            by_s.to_csv(OUT / "fit_by_strength.csv", index=False)
        pops = build_populations(fits)

        check, scale = split_half_check(t_cap, pops, rng)
        check.to_csv(OUT / "split_half_check.csv", index=False)
        pd.Series(scale, name="phi_scale").to_csv(OUT / "phi_scale.csv", index_label="population")
        print(check.round(3).to_string(), scale, f"[{time.time() - t0:.0f}s]", flush=True)

        cal = {lab: {**p, "phi": p["phi"] * scale[lab]} for lab, p in pops.items()}
        assert all(np.isfinite(p["phi"]) for p in cal.values()), scale
        designs = reference_designs()
        for name, (priors, accs, obj) in SELECTIONS.items():
            designs[name] = greedy_select(candidate_grid(priors, accs), {PRIMARY: cal[PRIMARY]}, obj, rng)[["prior", "accuracy", "ell"]]
        pd.concat([d.assign(design=n) for n, d in designs.items()]).to_csv(OUT / "designs.csv", index=False)
        print(f"designs selected [{time.time() - t0:.0f}s]", flush=True)

        jobs, seed = [], args.seed
        for name, items in designs.items():
            for lab, pop in cal.items():
                for gamma_fixed in ((False, True) if lab == PRIMARY else (False,)):
                    seed += 1
                    jobs.append((name, items, lab, pop, args.people, seed, gamma_fixed))
        jobs.sort(key=lambda j: j[2] != PRIMARY)  # the four-parameter scoring first
        evals = pd.DataFrame(pool.map(_eval_job, jobs))
    evals.to_csv(OUT / "design_reliability.csv", index=False)
    pc = population_strength_check(t_full, pops, scale, designs)
    pc.to_csv(OUT / "population_strength_check.csv", index=False)
    write_markdown(fits, pops, by_s, check, scale, designs, evals, pc, OUT / "summary.md")
    print("wrote", OUT / "summary.md", f"[{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
