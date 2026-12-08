"""Design simulation for a test that tells conservatism from distortion (Derek Powell's review of evid-reasoning PR 29).

The generating model is the evid-reasoning analysis plan's M4 with a weight on the prior added, in the plan's
symbols (`docs/conservatism-v-distortion-analysis-plan.md` §3.1):

    belief         logit pi1 = gamma * logit(prior) + alpha * ell       (alpha: weight on evidence; gamma: on the prior)
    report mean    mu = lam * pi1 + (1 - lam) / 2                       (lam: distortion, a pull toward 50%)
    report         y ~ Beta(mu * phi, (1 - mu) * phi), y clipped to [0.005, 0.995]

There is no lapse and no shortcut component: every report is fitted, as Derek's decision of 3 December
(`2026-12-03--10-02-48--no-contaminant-in-the-response-model.md`) asks. Each person has
theta = (log alpha, log gamma, logit lam) ~ N(m, diag(tau^2)); phi is one value per dataset.

Steps:
1. Fit the model and its sub-models to the stated-prior datasets the project kept: Augenblick et al. (2025)
   Study 1a (one-card questions) and Study 1b, trials with |log LR| <= 1.75 (the range both studies cover).
   Population values come from the marginal likelihood on a grid over each person's parameters (empirical
   Bayes). The same models are also fitted to Study 1a's full range (up to 3), and both fits are checked
   against the reports at each strength, including the capped fit's predictions for the stronger trials it
   did not see (the design review of 7 December).
2. Check the fitted model against each dataset's observed split-half reliability of alpha (replaces the
   calibration factor k of the earlier analysis).
3. Choose 30-item tests greedily from candidate grids (Fisher information, averaged over people drawn from
   each population), and evaluate them and fixed reference designs by simulating people and computing
   their grid posteriors: reliability of each parameter, how strongly the estimates trade off, and what the
   earlier least-squares beta measures.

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
DESIGN_MAX_S = 1.75   # evidence range of the fits that generate the designs' people (Study 1b's maximum)

NAMES = ("alpha", "gamma", "lam")
SYMBOL = {"alpha": "α (evidence)", "gamma": "γ (prior)", "lam": "λ (distortion)"}
FIXED = {"alpha": 1.0, "gamma": 1.0, "lam": 1.0}
FROM_Z = {"alpha": np.exp, "gamma": np.exp, "lam": expit}
RANGE = {"alpha": (np.log(0.02), np.log(20.0)), "gamma": (np.log(0.25), np.log(3.0)), "lam": (-1.0, 7.0)}
COARSE = {"alpha": 36, "gamma": 17, "lam": 25}
FINE = {"alpha": 71, "gamma": 31, "lam": 41}

# Sub-models fitted: which parameters vary by person (the rest are fixed at 1).
MODELS = {
    "Bayes (M1)": (),
    "evidence weight (M2)": ("alpha",),
    "distortion (M3)": ("lam",),
    "evidence weight + distortion (M4)": ("alpha", "lam"),
    "evidence + prior weights": ("alpha", "gamma"),
    "evidence + prior weights + distortion": ("alpha", "gamma", "lam"),
}


# --------------------------------------------------------------------------- model

def report_mean(alpha, gamma, lam, prior, ell):
    lp = logit(np.clip(prior, PRIOR_CLIP, 1 - PRIOR_CLIP))
    pi1 = expit(gamma * lp + alpha * ell)
    return np.clip(lam * pi1 + (1 - lam) / 2, MU_CLIP, 1 - MU_CLIP)


def beta_terms(mu, phi):
    """log Beta(y; mu phi, (1-mu) phi) = c + a log y + b log(1-y)."""
    a, b = mu * phi, (1 - mu) * phi
    return gammaln(phi) - gammaln(a) - gammaln(b), a - 1, b - 1


def info_mu(mu, phi):
    """Fisher information about the mean of a Beta(mu phi, (1-mu) phi) report."""
    return phi ** 2 * (polygamma(1, mu * phi) + polygamma(1, (1 - mu) * phi))


def mean_gradient(alpha, gamma, lam, prior, ell):
    """d mu / d (log alpha, log gamma, logit lam); arrays broadcast, last axis is the parameter."""
    lp = logit(np.clip(prior, PRIOR_CLIP, 1 - PRIOR_CLIP))
    pi1 = expit(gamma * lp + alpha * ell)
    slope = lam * pi1 * (1 - pi1)
    return np.stack([slope * alpha * ell, slope * gamma * lp, (pi1 - 0.5) * lam * (1 - lam)], axis=-1)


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
    mu = report_mean(v["alpha"][:, None], v["gamma"][:, None], v["lam"][:, None], data.prior[None], data.ell[None])
    c, a, b = beta_terms(mu, phi)
    return c @ data.cnt + a @ data.sly + b @ data.sl1y


# --------------------------------------------------------------------------- population fits

START = {"alpha": (np.log(0.7), np.log(0.5)), "gamma": (0.0, np.log(0.3)), "lam": (2.0, 0.0)}


def unpack(x, free):
    m = {n: x[1 + 2 * i] for i, n in enumerate(free)}
    tau = {n: float(np.exp(x[2 + 2 * i])) for i, n in enumerate(free)}
    return float(np.exp(x[0])), m, tau


def fit_population(data, free, sizes=COARSE):
    grid = Grid(free, sizes)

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
    source, model, free, prior, ell, y, unit = args
    t0 = time.time()
    r = fit_population(aggregate(prior, ell, y, unit), free)
    r.update(source=source, model=model, free=free, seconds=round(time.time() - t0))
    return r


def fit_all(t, pool):
    jobs = []
    for source, d in t.groupby("source"):
        varies = d["prior"].nunique() > 1
        for model, free in MODELS.items():
            if "gamma" in free and not varies:
                continue  # every prior is 50%: a weight on the prior is not identified
            jobs.append((source, model, free, d["prior"].to_numpy(), d["log_lr"].to_numpy(),
                         d["response"].to_numpy(), d["unit"].to_numpy()))
    fits = list(pool.map(_fit_job, jobs))
    for r in fits:
        d = t[t["source"] == r["source"]]
        r.update(n_trials=len(d), n_people=d["unit"].nunique(), aic=2 * r["k"] - 2 * r["logml"])
    return fits


def fits_frame(fits):
    rows = []
    for r in fits:
        row = {k: r[k] for k in ("source", "model", "n_people", "n_trials", "k", "logml", "aic", "phi", "seconds")}
        for n in NAMES:
            row[f"m_{n}"] = r["m"].get(n, np.nan)
            row[f"tau_{n}"] = r["tau"].get(n, np.nan)
        rows.append(row)
    f = pd.DataFrame(rows)
    f["d_aic"] = f["aic"] - f.groupby("source")["aic"].transform("min")
    return f


def populations(f):
    """Generating values: each source's full model; Study 1a borrows the prior weight from 1b."""
    full = f[f["model"] == "evidence + prior weights + distortion"].set_index("source")
    m4 = f[f["model"] == "evidence weight + distortion (M4)"].set_index("source")
    pops = {}
    for source in f["source"].unique():
        row = full.loc[source] if source in full.index else m4.loc[source]
        g = full.iloc[0]  # the source with varying priors
        m = {n: row[f"m_{n}"] for n in NAMES}
        tau = {n: row[f"tau_{n}"] for n in NAMES}
        if np.isnan(m["gamma"]):
            m["gamma"], tau["gamma"] = g["m_gamma"], g["tau_gamma"]
        pops[source] = {"m": m, "tau": tau, "phi": row["phi"], "gamma_from": source if source in full.index else g.name}
    return pops


# --------------------------------------------------------------------------- simulation

def draw_people(pop, n, rng, gamma_fixed=False):
    z = {}
    for k in NAMES:
        z[k] = np.clip(rng.normal(pop["m"][k], pop["tau"][k], n), *RANGE[k])
    if gamma_fixed:
        z["gamma"] = np.zeros(n)
    return z


def simulate_reports(z, items, phi, rng):
    v = {k: FROM_Z[k](z[k])[:, None] for k in NAMES}
    mu = report_mean(v["alpha"], v["gamma"], v["lam"], items["prior"].to_numpy()[None], items["ell"].to_numpy()[None])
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
    for s in range(0, n, chunk):
        sl = slice(s, s + chunk)
        sub = Data(data.prior, data.ell, data.cnt[:, sl], data.sly[:, sl], data.sl1y[:, sl])
        ll = loglik(grid, sub, pop["phi"]) + lp[:, None]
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
    """Simulate people answering the design and score them on the fine grid."""
    free = ("alpha", "lam") if gamma_fixed else NAMES
    grid = Grid(free, FINE)
    z = draw_people(pop, n_people, rng, gamma_fixed)
    y = simulate_reports(z, items, pop["phi"], rng)
    k = len(items)
    unit = np.repeat(np.arange(n_people), k)
    data = aggregate(np.tile(items["prior"].to_numpy(), n_people), np.tile(items["ell"].to_numpy(), n_people),
                     y.ravel(), unit, n_people)
    mean, var, corr = posterior_summary(grid, data, pop)
    pv = prior_var(grid, pop)
    out = {}
    for p in grid.free:
        out[f"rel_{p}"] = 1 - var[p].mean() / pv[p]
        out[f"r2_{p}"] = np.corrcoef(mean[p], z[p])[0, 1] ** 2
    for (a, b), c in corr.items():
        out[f"post_corr_{a}_{b}"] = float(np.mean(c))
        out[f"est_corr_{a}_{b}"] = float(np.corrcoef(mean[a], mean[b])[0, 1])
    b_ls = least_squares_beta(items, y)
    out["ls_beta_vs_alpha"] = spearmanr(b_ls, z["alpha"])[0]
    out["ls_beta_vs_lam"] = spearmanr(b_ls, z["lam"])[0]
    out["ls_beta_vs_gamma"] = spearmanr(b_ls, z["gamma"])[0] if not gamma_fixed else np.nan
    return out


# --------------------------------------------------------------------------- fit by strength

S_BINS = [-0.01, 0.26, 0.55, 1.1, 1.6, 1.76, 2.1, 2.6, 3.1]  # 1.76 splits the capped range from beyond it


def fit_by_strength(t_fit, t_pred, pops, label, chunk=100):
    """Does the fitted model reproduce the reports at each evidence strength?

    Each person's posterior comes from their trials in t_fit; predictions are for their trials in t_pred, so
    trials stronger than the fit's range are predicted out of sample. Reports are folded so the evidence points
    toward H. Each trial's prediction is its person's posterior expectation (fitted noise) of the mean report
    and of the chance of answering 97% or more.
    """
    rows = []
    for source, df in t_fit.groupby("source"):
        pop = pops[source]
        grid = Grid(("alpha", "gamma", "lam") if df["prior"].nunique() > 1 else ("alpha", "lam"), FINE)
        n = int(df["unit"].max()) + 1
        data = aggregate(df["prior"].to_numpy(), df["log_lr"].to_numpy(), df["response"].to_numpy(), df["unit"].to_numpy(), n)
        code = df.drop_duplicates("subject_id").set_index("subject_id")["unit"]
        d = t_pred[(t_pred["source"] == source) & t_pred["subject_id"].isin(code.index)]
        unit_of = code.loc[d["subject_id"]].to_numpy()
        neg = d["log_lr"].to_numpy() < 0
        prior_f = np.where(neg, 1 - d["prior"].to_numpy(), d["prior"].to_numpy())
        ell_f = np.abs(d["log_lr"].to_numpy())
        y_f = np.where(neg, 1 - d["response"].to_numpy(), d["response"].to_numpy())
        pe = np.column_stack([np.round(prior_f, 9), np.round(ell_f, 9)])
        items, inv = np.unique(pe, axis=0, return_inverse=True)
        inv = np.asarray(inv).ravel()
        v = grid.val
        mu = report_mean(v["alpha"][:, None], v["gamma"][:, None], v["lam"][:, None], items[None, :, 0], items[None, :, 1])
        hi = beta_dist.sf(0.965, mu * pop["phi"], (1 - mu) * pop["phi"])
        lp = grid.log_prior(pop["m"], pop["tau"])
        pm, ph = np.empty((n, len(items))), np.empty((n, len(items)))
        for s in range(0, n, chunk):
            sl = slice(s, s + chunk)
            sub = Data(data.prior, data.ell, data.cnt[:, sl], data.sly[:, sl], data.sl1y[:, sl])
            ll = loglik(grid, sub, pop["phi"]) + lp[:, None]
            w = np.exp(ll - logsumexp(ll, axis=0))
            pm[sl], ph[sl] = w.T @ mu, w.T @ hi
        u = unit_of
        f = pd.DataFrame({"S": ell_f, "obs_mean": y_f, "pred_mean": pm[u, inv], "obs_97": (y_f >= 0.965).astype(float),
                          "pred_97": ph[u, inv]})
        f["bin"] = pd.cut(f["S"], S_BINS)
        for _, g in f.groupby("bin", observed=True):
            rows.append({"fit": label, "source": source, "within_fit": g["S"].max() <= df["log_lr"].abs().max() + 0.01, "S_low": g["S"].min(), "S_high": g["S"].max(), "trials": len(g),
                         **{c: g[c].mean() for c in ("obs_mean", "pred_mean", "obs_97", "pred_97")}})
    return pd.DataFrame(rows)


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
    v = {k: FROM_Z[k](z[k])[d["unit"].to_numpy()] for k in NAMES}
    mu = report_mean(v["alpha"], v["gamma"], v["lam"], d["prior"].to_numpy(), d["log_lr"].to_numpy())
    y = rng.beta(mu * pop["phi"], (1 - mu) * pop["phi"])
    sim["response"] = np.clip(np.round(y * 100) / 100, Y_CLIP, 1 - Y_CLIP)
    return sim


PHI_SCALES = (1.0, 0.7, 0.5, 0.35, 0.25, 0.18)


def split_half_check(t, pops, rng, n_splits=10):
    """Observed split-half reliability of alpha against people simulated from the fit, with phi scaled down.

    The phi scale at which simulated split-half matches the observed one (interpolated in log scale) is the
    calibrated noise used for the designs.
    """
    rows, scale = [], {}
    for source, d in t.groupby("source"):
        pop = pops[source]
        grid = Grid(("alpha", "gamma", "lam") if d["prior"].nunique() > 1 else ("alpha", "lam"), FINE)
        tpp = len(d) / d["unit"].nunique()
        obs = split_half_alpha(d, grid, pop, rng, n_splits)
        rows.append({"source": source, "data": "observed", "phi_scale": np.nan, "trials_per_person": tpp,
                     "split_half_alpha": float(np.median(obs)), "low": float(np.percentile(obs, 10)),
                     "high": float(np.percentile(obs, 90))})
        sims = []
        for c in PHI_SCALES:
            p = {**pop, "phi": pop["phi"] * c}
            rs = split_half_alpha(simulate_frame(d, p, rng), grid, p, rng, n_splits)
            sims.append(float(np.median(rs)))
            rows.append({"source": source, "data": "simulated from the fit", "phi_scale": c, "trials_per_person": tpp,
                         "split_half_alpha": sims[-1], "low": float(np.percentile(rs, 10)),
                         "high": float(np.percentile(rs, 90))})
        target = float(np.median(obs))
        # simulated split-half falls as phi falls; interpolate log(scale) on it
        x, y = np.array(sims)[::-1], np.log(np.array(PHI_SCALES))[::-1]
        scale[source] = float(np.exp(np.interp(target, x, y))) if np.all(np.diff(x) > 0) else np.nan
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


def item_information(items, people, phi):
    """Fisher information about (log alpha, log gamma, logit lam) per person and item: people x items x 3 x 3."""
    v = {k: FROM_Z[k](people[k])[:, None] for k in NAMES}
    p, e = items["prior"].to_numpy()[None], items["ell"].to_numpy()[None]
    mu = report_mean(v["alpha"], v["gamma"], v["lam"], p, e)
    g = mean_gradient(v["alpha"], v["gamma"], v["lam"], p, e)
    return info_mu(mu, phi)[..., None, None] * g[..., :, None] * g[..., None, :]


def fisher_reliability(info_sum, prior_prec, tau2):
    cov = np.linalg.inv(info_sum + prior_prec)
    return 1 - np.diagonal(cov, axis1=-2, axis2=-1).mean(axis=0) / tau2


OBJECTIVES = {
    "alpha": lambda rel: rel[..., 0],
    "alpha and lam": lambda rel: (rel[..., 0] + rel[..., 2]) / 2,
    "all three": lambda rel: rel.mean(axis=-1),
}


def greedy_select(cands, pops, objective, rng, n_people=400):
    """Add items one at a time to raise the objective in the worst-served population."""
    infos, precs, taus = [], [], []
    for pop in pops.values():
        people = draw_people(pop, n_people, rng)
        infos.append(item_information(cands, people, pop["phi"]))
        tau2 = np.array([pop["tau"][k] ** 2 for k in NAMES])
        precs.append(np.diag(1 / tau2))
        taus.append(tau2)
    sums = [np.zeros((n_people, 3, 3)) for _ in pops]
    counts = np.zeros(len(cands), int)
    for _ in range(N_TRIALS):
        score = np.full(len(cands), np.inf)
        for I, S, P, t2 in zip(infos, sums, precs, taus):
            rel = fisher_reliability(S[:, None] + I, P, t2)   # candidates x 3
            score = np.minimum(score, OBJECTIVES[objective](rel))
        score[counts >= MAX_REPEATS] = -np.inf
        k = int(np.argmax(score))
        counts[k] += 1
        for i, I in enumerate(infos):
            sums[i] = sums[i] + I[:, k]
    chosen = cands.loc[np.repeat(np.arange(len(cands)), counts)].reset_index(drop=True)
    return chosen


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


SELECTIONS = {
    # name: (priors, accuracies, objective)
    "selected for α: ≤ 80%, priors 10–90%": ([.1, .2, .3, .4, .5, .6, .7, .8, .9], [.55, .6, .65, .7, .75, .8], "alpha"),
    "selected for α and λ: ≤ 80%, priors 10–90%": ([.1, .2, .3, .4, .5, .6, .7, .8, .9], [.55, .6, .65, .7, .75, .8],
                                                    "alpha and lam"),
    "selected for α and λ: ≤ 90%, priors 10–90%": ([.1, .2, .3, .4, .5, .6, .7, .8, .9],
                                                    [.55, .6, .65, .7, .75, .8, .85, .9], "alpha and lam"),
    "selected for all three: ≤ 80%, priors 10–90%": ([.1, .2, .3, .4, .5, .6, .7, .8, .9],
                                                      [.55, .6, .65, .7, .75, .8], "all three"),
    "selected for all three: ≤ 80%, priors 2–98%": ([.02, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .98],
                                                     [.55, .6, .65, .7, .75, .8], "all three"),
}


def describe(items):
    s = items["ell"].abs()
    return {"trials": len(items), "priors": f"{items['prior'].min():.0%}–{items['prior'].max():.0%}",
            "at 50% prior": int((items["prior"] == 0.5).sum()), "uninformative": int((s == 0).sum()),
            "median S": round(float(s.median()), 2), "max S": round(float(s.max()), 2)}


def _eval_job(args):
    name, items, source, pop, n_people, seed, gamma_fixed, noise = args
    r = evaluate_design(items, pop, n_people, np.random.default_rng(seed), gamma_fixed)
    r.update(design=name, source=source, noise=noise, gamma=("fixed at 1" if gamma_fixed else "estimated"))
    return r


# --------------------------------------------------------------------------- power

def n_for_r(r, power=0.8, alpha=0.05):
    za, zb = norm.ppf(1 - alpha / 2), norm.ppf(power)
    return int(np.ceil(((za + zb) / np.arctanh(r)) ** 2 + 3))


# --------------------------------------------------------------------------- write-up

def fmt(x, nd=2):
    return "" if pd.isna(x) else f"{x:.{nd}f}".replace("-", "−")


def findings(fits, fits_full, by_s, check, scale, evals):
    """The main results, with their numbers read from the tables below."""
    f = fits.set_index(["source", "model"])
    e = evals[(evals["noise"] == "calibrated") & (evals["gamma"] == "estimated")]
    w = lambda d, c: e.loc[e["design"] == d, c].min()
    W = lambda d, c: e.loc[e["design"] == d, c].iloc[np.argmax(np.abs(e.loc[e["design"] == d, c].to_numpy()))]
    e1 = evals[(evals["noise"] == "calibrated") & (evals["gamma"] == "fixed at 1")]
    old, pilot = "earlier robust test (97% only, priors 10–80%)", "current pilot list (75–97%, priors 20–80%)"
    a_only, a_lam = "selected for α: ≤ 80%, priors 10–90%", "selected for α and λ: ≤ 80%, priors 10–90%"
    three, ext = "selected for all three: ≤ 80%, priors 10–90%", "selected for all three: ≤ 80%, priors 2–98%"
    ex = lambda x: np.exp(x)
    m2 = {s: ex(f.loc[(s, "evidence weight (M2)"), "m_alpha"]) for s in ("Augenblick 1a", "Augenblick 1b")}
    best = fits.loc[fits.groupby("source")["d_aic"].idxmin()].set_index("source")["model"].to_dict()
    obs = check[check["data"] == "observed"].set_index("source")["split_half_alpha"]
    sim = check[(check["data"] != "observed") & (check["phi_scale"] == 1.0)].set_index("source")["split_half_alpha"]
    gain = (e1.groupby("design")["rel_alpha"].min() - e.groupby("design")["rel_alpha"].min())
    cap = by_s[by_s["fit"].str.startswith("S ≤") & (by_s["source"] == "Augenblick 1a")]
    strong = cap.loc[cap["S_low"].idxmax()]
    best_full = fits_full.loc[fits_full["d_aic"].idxmin()]
    full = by_s[~by_s["fit"].str.startswith("S ≤") & (by_s["source"] == "Augenblick 1a")]
    strong_full = full.loc[full["S_low"].idxmax()]
    lam_designs = [a_lam, "selected for α and λ: ≤ 90%, priors 10–90%", three, ext]
    lam_1b = e[(e["source"] == "Augenblick 1b") & e["design"].isin(lam_designs)]["rel_lam"]
    return [
        "## What this shows", "",
        "1. **Without a lapse, most of the measured conservatism in these two studies moves into distortion.** With a weight on evidence "
        f"alone (M2), the median person's α is {fmt(m2['Augenblick 1a'])} in Study 1a and {fmt(m2['Augenblick 1b'])} in Study 1b. "
        "The best model in each adds distortion (and, in 1b, a weight on the prior), and there the median α is "
        + " and ".join(f"{fmt(ex(f.loc[(s, b), 'm_alpha']))} ({s.split()[-1]})" for s, b in best.items())
        + ", with median λ of " + " and ".join(fmt(expit(f.loc[(s, b), "m_lam"])) for s, b in best.items())
        + ". The best models win by "
        + " and ".join(f"{f.loc[(s, 'evidence weight (M2)'), 'd_aic']:.0f}" for s in best) + " AIC over M2. In Study 1a, where "
        "every prior is 50%, this may instead be strength-insensitive updating, which this model cannot represent (see the fits).",
        "2. **The fitted noise is still too small.** People simulated from the fits give split-half reliability of α of "
        + " and ".join(f"{fmt(sim[s])} against {fmt(obs[s])} observed ({s})" for s in obs.index)
        + ". Every design is scored with φ scaled down until the two match (× "
        + ", ".join(f"{fmt(c)} in {s.split()[-1]}" for s, c in scale.items()) + ").",
        "3. **Within the fitted range, items capped at 80% measure α well; what the simulation says about 97% items is not usable.** "
        f"In the worse population, α's reliability is {fmt(w(a_only, 'rel_alpha'))} for items capped at 80% (S ≤ 1.39) chosen for α, "
        f"against {fmt(w(pilot, 'rel_alpha'))} for the current pilot list and {fmt(w(old, 'rel_alpha'))} for the earlier 97%-only test. "
        f"The last two rest on the model beyond S = {DESIGN_MAX_S}, and the model does not hold there: at Study 1a's strongest "
        f"evidence (S = {fmt(strong['S_low'])}), predicted from each person's weaker trials, the fit expects a mean report of "
        f"{strong['pred_mean']:.2f} with {strong['pred_97']:.0%} of answers at 97% or more; people give {strong['obs_mean']:.2f} and "
        f"{strong['obs_97']:.0%}. Fitted to Study 1a's full range instead, the best model ({best_full['model']}) gets the mean right "
        f"({strong_full['pred_mean']:.2f}) but expects {strong_full['pred_97']:.0%} of answers at 97% or more, and puts a spread at the "
        "bound of the search, so it cannot stand in as a population either. So these results neither show that 97% items are worse nor "
        "that they are better. "
        "The selection still takes the strongest evidence allowed: it rarely picks sources right less than 75 times in 100, so evidence "
        "below S = 0.6 would have to be added by rule if the strength-dependent form is to be tested.",
        "4. **α and λ cannot both be measured well per person in 30 items in the Study 1a population.** Chosen for α alone, λ's "
        f"reliability is {fmt(w(a_only, 'rel_lam'))}; chosen for both, α {fmt(w(a_lam, 'rel_alpha'))} and λ {fmt(w(a_lam, 'rel_lam'))}. "
        "λ is hardest there because people in Study 1a differ little in it; in the Study 1b population the designs chosen for λ reach "
        f"{fmt(lam_1b.min())}–{fmt(lam_1b.max())}. In each person's posterior α and λ correlate {fmt(W(a_lam, 'post_corr_alpha_lam'))}.",
        "5. **The prior weight is barely measurable, and the data cannot say whether extreme priors help.** γ's reliability is "
        f"{fmt(w(three, 'rel_gamma'))} for a test chosen for all three parameters with priors of 10–90%, and "
        f"{fmt(w(ext, 'rel_gamma'))} with priors of 2–98% allowed. γ is fitted only from Study 1b's priors of 25%, 33% and 50%, so "
        "the second figure rests on the model far outside its data. If people's prior weight really is 1 and the score assumes it "
        f"(a different simulated population, not a different score for the same people), α's reliability changes by "
        f"{fmt(gain.min())} to {fmt(gain.max())} across designs.",
        "6. **On items inside the fitted range, the earlier least-squares β tracks α; on strong items the model says it tracks λ, but "
        "that reading is an extrapolation.** On the items capped at 80% chosen for α, it correlates "
        f"{fmt(w(a_only, 'ls_beta_vs_alpha'))} with a simulated person's true α and {fmt(W(a_only, 'ls_beta_vs_lam'))} with their "
        f"true λ. On the 97%-only test the figures are {fmt(w(old, 'ls_beta_vs_alpha'))} and {fmt(W(old, 'ls_beta_vs_lam'))}, from "
        "simulated answers at S = 3.48, beyond any fitted data and where neither fit matches the reports (point 3).", "",
    ]


def _full_range_note(fits_full):
    """Flag spreads that the full-range fit pushed to the bounds of the search (0.03 and 5)."""
    out = []
    for r in fits_full.itertuples():
        hit = [f"SD of {'log α' if n == 'alpha' else 'logit λ'} {getattr(r, f'tau_{n}'):.2f}" for n in ("alpha", "lam")
               if not pd.isna(getattr(r, f"tau_{n}")) and (getattr(r, f"tau_{n}") > 4.9 or getattr(r, f"tau_{n}") < 0.06)]
        if hit:
            out.append(f"- {r.model}: " + ", ".join(hit) + " (search bounds 0.03 and 5.00).")
    if out:
        out = ["Spreads at or near the bounds of the search, a sign that a normal spread does not describe the people:", "", *out]
    return out


def write_markdown(fits, fits_full, pops, by_s, check, scale, designs, evals, path):
    L = ["# A test that separates conservatism from distortion: design simulation", "",
         "Answers Derek Powell's review of evid-reasoning PR 29 (7 December 2026): items selected with a generating model that "
         "has a weight on evidence (α), a weight on the prior (γ) and a distortion of the report (λ), with no lapse or shortcut "
         "component, and per-person recovery and trade-offs reported for each design. Script: "
         "`scripts/design_conservatism_distortion.py`; tests: `tests/test_conservatism_distortion.py`.", "",
         *findings(fits, fits_full, by_s, check, scale, evals),
         "## Model", "",
         "Symbols as in the analysis plan (`docs/conservatism-v-distortion-analysis-plan.md` §3.1 in evid-reasoning), with γ added:", "",
         "- belief: logit π₁ = γ · logit(prior) + α · ℓ, where ℓ is the signed log likelihood ratio and S = |ℓ|;",
         "- expected report: μ = λ · π₁ + (1 − λ) / 2;",
         "- report: Beta(μφ, (1 − μ)φ), reports clipped to [0.5%, 99.5%]. Simulated reports are rounded to whole percent.", "",
         "Every report is fitted: there is no lapse, no repeat-the-prior, evidence-only or 50% component. Each person has their own "
         "(log α, log γ, logit λ), drawn from independent normals; φ is one value per dataset.", "",
         "Strength in this file is S = |log likelihood ratio|. One signal from a source right a times in 100 has S = ln(a / (100 − a)):", "",
         "| source right | likelihood ratio | S |", "|---|---|---|"]
    for a in (55, 60, 65, 70, 75, 80, 90, 97):
        L.append(f"| {a} in 100 | {a / (100 - a):.2f} | {np.log(a / (100 - a)):.2f} |")
    L += ["", "## Where every input comes from", "",
          "| input | value | comes from |", "|---|---|---|"]
    for s, p in pops.items():
        L.append(f"| {s}: population means and spreads of log α, logit λ | α median {np.exp(p['m']['alpha']):.2f} (SD of log α {p['tau']['alpha']:.2f}); "
                 f"λ median {expit(p['m']['lam']):.2f} (SD of logit λ {p['tau']['lam']:.2f}) | empirical-Bayes fit of the full model to the "
                 f"dataset (table below) |")
        L.append(f"| {s}: γ | median {np.exp(p['m']['gamma']):.2f} (SD of log γ {p['tau']['gamma']:.2f}) | "
                 + ("the same fit" if p["gamma_from"] == s else f"borrowed from {p['gamma_from']}: every prior in {s} is 50%, where γ does nothing")
                 + " |")
        L.append(f"| {s}: response noise φ | {p['phi']:.1f} | the same fit, all reports included |")
    L += ["| correlations between a person's parameters | 0 | assumed; not estimated |",
          "| noise calibration | φ × " + ", ".join(f"{fmt(c)} ({s})" for s, c in scale.items())
          + " | the scale at which people simulated from the fit match the dataset's observed split-half reliability of α "
          "(section below); no other calibration |",
          "", "Data: Augenblick, Lazarus & Thaler (2025) Study 1a (one-card questions, symmetric and asymmetric decks; prior always 50%) and Study 1b "
          f"(priors 25%, 33%, 50%), trials with S ≤ {DESIGN_MAX_S} (Study 1b's strongest; Study 1a's one-card questions reach 3.00, fitted separately below). These are the stated-prior datasets the project kept and has not "
          "stopped: Enke & Graeber and Hill were stopped on 7 December, and Buser, Dickinson and Powell use the person's own previous report as the "
          "prior, which under this model is itself distorted. Two datasets from one paper is a narrow base.", "",
          "## Which model the data support, with no lapse", "",
          "Per-person parameters marginalised on a grid; AIC counts the population parameters.", "",
          "| dataset | model | people | trials | ΔAIC | φ | α median (SD log) | γ median (SD log) | λ median (SD logit) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for _, r in fits.sort_values(["source", "d_aic"]).iterrows():
        cell = lambda n, f: "" if pd.isna(r[f"m_{n}"]) else f"{f(r[f'm_{n}']):.2f} ({r[f'tau_{n}']:.2f})"
        L.append(f"| {r['source']} | {r['model']} | {r['n_people']} | {r['n_trials']} | {r['d_aic']:.0f} | {r['phi']:.1f} | "
                 f"{cell('alpha', np.exp)} | {cell('gamma', np.exp)} | {cell('lam', expit)} |")
    L += ["", "Study 1a's distortion-only fit (M3) put the spread of logit λ at its upper bound, a sign that a normal spread does not "
          "describe it; it is not used. In Study 1a every prior is 50%, so α and λ are told apart only by how the update changes with "
          "strength. α above 1 with λ near 0.6 is also how this model represents strength-insensitive updating (over-reaction to weak "
          "evidence, under-reaction to strong), which the plan's M5/M6 model directly and this simulation does not include.",
          "", "## Does the fit hold at strong evidence?", "",
          "Added after the design review of 7 December, which noted that the verdicts on strong items rested on the model beyond the "
          f"range it was fitted to (S ≤ {DESIGN_MAX_S}). Study 1a's one-card questions reach S = 3.00, so the same models were also fitted to "
          "its full range:", "",
          "| model (Study 1a, full range) | people | trials | ΔAIC | φ | α median (SD log) | λ median (SD logit) |", "|---|---|---|---|---|---|---|",
          *[f"| {r.model} | {r.n_people} | {r.n_trials} | {r.d_aic:.0f} | {r.phi:.1f} | "
            + ("" if pd.isna(r.m_alpha) else f"{np.exp(r.m_alpha):.2f} ({r.tau_alpha:.2f})") + " | "
            + ("" if pd.isna(r.m_lam) else f"{expit(r.m_lam):.2f} ({r.tau_lam:.2f})") + " |"
            for r in fits_full.sort_values("d_aic").itertuples()],
          "", *_full_range_note(fits_full), "",
          "Reports by evidence strength, folded so the evidence points toward H. Predicted: each trial's expectation under its person's "
          "posterior at the fitted noise. For the capped fit, trials stronger than 1.75 are predicted from each person's weaker trials "
          "alone (out of sample). No dataset here reaches the 97% items (S = 3.48).", "",
          "| fit | dataset | S | in the fit | trials | mean report: observed | predicted | reports of 97% or more: observed | predicted |",
          "|---|---|---|---|---|---|---|---|---|",
          *[f"| {r.fit} | {r.source} | {r.S_low:.2f}–{r.S_high:.2f} | {'yes' if r.within_fit else 'no'} | {r.trials} | {r.obs_mean:.3f} | "
            f"{r.pred_mean:.3f} | {r.obs_97:.1%} | {r.pred_97:.1%} |" for r in by_s.itertuples()],
          "", "## Is the fitted model as noisy as people are?", "",
          "Split-half reliability of each person's α (posterior mean, Spearman–Brown, median of 10 random splits) in the real data and in "
          "people simulated from the fit on the same trials. If the fit understated the noise, the simulated value would be higher.", "",
          "| dataset | trials per person | data | φ × | split-half α (10th–90th percentile) |", "|---|---|---|---|---|"]
    for _, r in check.iterrows():
        L.append(f"| {r['source']} | {r['trials_per_person']:.0f} | {r['data']} | {fmt(r['phi_scale'])} | "
                 f"{fmt(r['split_half_alpha'])} ({fmt(r['low'])}–{fmt(r['high'])}) |")
    L += ["", "Calibrated noise: φ multiplied by " + ", ".join(f"{fmt(c)} in {s}" for s, c in scale.items())
          + ", the scale at which the simulated split-half matches the observed one. The designs below are scored at the calibrated "
          "noise unless the column says otherwise. This replaces the calibration factor k of the earlier analysis: the noise itself is "
          "raised, inside the generating model, so every design is scored with the same, noisier people."]
    L += ["", "## Designs", "",
          "Selected designs were built from the candidate grid one item at a time (each item at most twice), choosing the item that most raises "
          "the objective in the worse-served of the two populations, by Fisher information. Every design was then scored by simulating 1,000 people "
          "per population and computing each person's grid posterior.", "",
          "| design | priors | at 50% | uninformative | median S | max S |", "|---|---|---|---|---|---|"]
    for name, items in designs.items():
        d = describe(items)
        L.append(f"| {name} | {d['priors']} | {d['at 50% prior']} | {d['uninformative']} | {d['median S']} | {d['max S']} |")
    L += ["", "### Reliability of each person's parameters (30 trials)", "",
          "Reliability = 1 − mean posterior variance / population variance, at the calibrated noise; worse of the two populations, "
          "then each population. \"γ\" says whether each person's prior weight is estimated or the stated prior is taken as exact (and "
          "people are simulated that way).", "",
          "| design | γ | α | λ | γ (prior weight) | α per population (1a / 1b) | λ per population | α at the fitted noise | n for r = .5 (α) |",
          "|---|---|---|---|---|---|---|---|---|"]
    base = evals[evals["noise"] == "calibrated"]
    half = evals[evals["noise"] == "fitted"]
    for name in designs:
        for gm in ("estimated", "fixed at 1"):
            e = base[(base["design"] == name) & (base["gamma"] == gm)].set_index("source")
            if e.empty:
                continue
            h = half[(half["design"] == name) & (half["gamma"] == gm)]
            worst_a = e["rel_alpha"].min()
            L.append(f"| {name} | {gm} | {fmt(worst_a)} | {fmt(e['rel_lam'].min())} | {fmt(e['rel_gamma'].min()) if 'rel_gamma' in e else ''} | "
                     f"{' / '.join(fmt(x) for x in e['rel_alpha'])} | {' / '.join(fmt(x) for x in e['rel_lam'])} | "
                     f"{fmt(h['rel_alpha'].min()) if not h.empty else ''} | {n_for_r(0.5 * worst_a) if worst_a > 0 else ''} |")
    L += ["", "\"n for r = .5\" is the number of people needed to detect a true correlation of 0.5 between α in two blocks of this design "
          "(two-sided 5%, power 0.8), with the observed correlation attenuated by the worse population's reliability.", "",
          "### How strongly the estimates trade off, and what the earlier score measured", "",
          "Posterior correlation: the mean, across people, of the correlation between two parameters in one person's posterior (0 means the "
          "design separates them). Least-squares β is the earlier score (regression of report log-odds on prior log-odds and ℓ, no intercept); "
          "the last two columns are its rank correlations, across simulated people, with their true α and true λ. Worse population "
          "(largest absolute value) shown.", "",
          "| design | posterior corr α–λ | α–γ | γ–λ | least-squares β with true α | with true λ |", "|---|---|---|---|---|---|"]
    for name in designs:
        e = base[(base["design"] == name) & (base["gamma"] == "estimated")]
        worst = lambda c: e[c].iloc[np.argmax(np.abs(e[c].to_numpy()))]
        L.append(f"| {name} | {fmt(worst('post_corr_alpha_lam'))} | {fmt(worst('post_corr_alpha_gamma'))} | "
                 f"{fmt(worst('post_corr_gamma_lam'))} | {fmt(e['ls_beta_vs_alpha'].min())} | {fmt(worst('ls_beta_vs_lam'))} |")
    L += ["", "### The selected items", ""]
    for name, items in designs.items():
        if not name.startswith("selected"):
            continue
        g = items.groupby(["prior", "accuracy"]).size().reset_index(name="n")
        cells = ", ".join(f"{p:.0%}/{'none' if a == 0.5 else f'{a:.0%}'}×{n}" for p, a, n in g.itertuples(index=False))
        L.append(f"- **{name}** (prior/source accuracy × trials, for and against pooled): {cells}")
    path.write_text("\n".join(L) + "\n")


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--people", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--report", action="store_true", help="rewrite summary.md from the saved CSVs")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.report:
        fits = pd.read_csv(OUT / "population_fits.csv")
        dz = pd.read_csv(OUT / "designs.csv")
        designs = {n: d.drop(columns="design").reset_index(drop=True) for n, d in dz.groupby("design", sort=False)}
        scale = pd.read_csv(OUT / "phi_scale.csv", index_col="source")["phi_scale"].to_dict()
        write_markdown(fits, pd.read_csv(OUT / "population_fits_full_range.csv"), populations(fits), pd.read_csv(OUT / "fit_by_strength.csv"), pd.read_csv(OUT / "split_half_check.csv"), scale, designs,
                       pd.read_csv(OUT / "design_reliability.csv"), OUT / "summary.md")
        return
    rng = np.random.default_rng(args.seed)

    t = source_trials(DESIGN_MAX_S)
    t_full = source_trials()
    cols = ["source", "model", "d_aic", "phi", "m_alpha", "tau_alpha", "m_gamma", "tau_gamma", "m_lam", "tau_lam", "seconds"]
    with ProcessPoolExecutor(args.workers) as pool:
        t0 = time.time()
        fits = fits_frame(fit_all(t, pool))
        fits.to_csv(OUT / "population_fits.csv", index=False)
        print(fits[cols].round(3).to_string(), f"\n[{time.time() - t0:.0f}s]", flush=True)
        pops = populations(fits)
        # Study 1a over its full range (Study 1b has nothing above the cap)
        fits_full = fits_frame(fit_all(t_full[t_full["source"] == "Augenblick 1a"], pool))
        fits_full.to_csv(OUT / "population_fits_full_range.csv", index=False)
        print(fits_full[cols].round(3).to_string(), flush=True)
        best_full = fits_full.loc[fits_full["d_aic"].idxmin()]
        pop_full = {"Augenblick 1a": {"m": {n: best_full[f"m_{n}"] if not np.isnan(best_full[f"m_{n}"]) else 0.0 for n in NAMES},
                                      "tau": {n: best_full[f"tau_{n}"] if not np.isnan(best_full[f"tau_{n}"]) else 1.0 for n in NAMES},
                                      "phi": best_full["phi"]}}
        by_s = pd.concat([fit_by_strength(t, t_full, pops, f"S ≤ {DESIGN_MAX_S} (generates the designs)"),
                          fit_by_strength(t_full[t_full["source"] == "Augenblick 1a"], t_full, pop_full,
                                          f"full range ({best_full['model']})")], ignore_index=True)
        by_s.to_csv(OUT / "fit_by_strength.csv", index=False)
        print(by_s.round(3).to_string(), flush=True)

        check, scale = split_half_check(t, pops, rng)
        check.to_csv(OUT / "split_half_check.csv", index=False)
        pd.Series(scale, name="phi_scale").to_csv(OUT / "phi_scale.csv", index_label="source")
        print(check.round(3).to_string(), scale, flush=True)

        cal = {s: {**p, "phi": p["phi"] * scale[s]} for s, p in pops.items()}
        designs = reference_designs()
        for name, (priors, accs, obj) in SELECTIONS.items():
            designs[name] = greedy_select(candidate_grid(priors, accs), cal, obj, rng)[["prior", "accuracy", "ell"]]
        pd.concat([d.assign(design=n) for n, d in designs.items()]).to_csv(OUT / "designs.csv", index=False)

        jobs, seed = [], args.seed
        for name, items in designs.items():
            for source, pop in pops.items():
                for noise, c in (("fitted", 1.0), ("calibrated", scale[source])):
                    p = {**pop, "phi": pop["phi"] * c}
                    for gamma_fixed in (False, True):
                        seed += 1
                        jobs.append((name, items, source, p, args.people, seed, gamma_fixed, noise))
        evals = pd.DataFrame(pool.map(_eval_job, jobs))
    evals.to_csv(OUT / "design_reliability.csv", index=False)
    write_markdown(fits, fits_full, pops, by_s, check, scale, designs, evals, OUT / "summary.md")
    print("wrote", OUT / "summary.md")


if __name__ == "__main__":
    main()
