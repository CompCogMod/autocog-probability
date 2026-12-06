"""Score β on Powell's (2022) life events with the strategy-mixture model, base rate as a latent belief.

The 30 scoring items are scored with `llo_strategy_mix` (theories/probability_updating): on each
trial a person either repeats the prior, takes the evidence alone, says 50%, or integrates
(posterior log-odds = α · prior log-odds + β · log LR, Gaussian noise σ in log-odds), with a lapse
rate and the shared rounding stage. The planned scoring estimates each person's α, β and three
shortcut shares together, with σ, lapses and rounding at the study's values and the between-person
spreads as priors (main_probability_test_length.py, "shortcuts estimated"). This module does the
same for the personal-risk block (`person_map`), with two changes that Powell's task needs:

1. **The base rate is a latent belief.** The evidence is logit(true rate) − logit(b), where b is
   what the person believes the average person's chance is. Their typed answer is a noisy reading
   of b: logit(answer) = logit(b) + noise with SD σ, the same noise as every other report
   (evid-reasoning's decision of 2026-12-02: one noise for all reports). Across people, logit(b)
   for an event is normal with the event's mean and spread (estimated from the answers, minus
   the report noise). Given the answer, logit(b) is then normal with a mean shrunk toward the
   event mean and a known variance, so the integrated answer has mean
   α · logit(prior) + β · (logit(rate) − shrunk logit(b)) and variance σ² + β² · (that variance).
   This is the errors-in-variables correction: β is no longer pulled down by noise in the answer.
   The distribution of b across people (normal, per event, independent of the prior) is a
   choice made here; evid-reasoning has not settled it.
2. **The evidence-only shortcut is "adopt the true rate".** Ignoring one's own prior and taking
   the evidence alone means answering the stated base rate (15% of Powell's answers equal it).
   The urn model's evidence-only answer, expit(log LR), has no meaning here.

The own-chance prior is taken at face value, as the stated prior of the urn items is.

Variants (for comparison): `latent` (the model above), `face` (the answer taken as the belief,
adopt-the-rate shortcut), `urn` (`llo_strategy_mix` exactly, with the face-value LLR; reproduces
its fit in results/probability_updating/comparison/fits.csv).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, ndtr

from main_probability_reliability import icc_binary

K = 101
W = 5                                     # rounding to 5 or 10 moves a report at most 5 bins
OFFS = np.arange(-W, W + 1)               # window of bins around the observed one
EDGES = np.clip((np.arange(K + 1) - 0.5) / (K - 1), 0.0, 1.0)
with np.errstate(divide="ignore"):
    ZEDGE = np.log(EDGES) - np.log1p(-EDGES)
FLOOR = 1e-12
B1_CLIP = 0.005                           # as the paper and the converter
POP = ["alpha", "beta", "sigma", "rho_prior", "rho_evidence", "rho_half", "epsilon", "round10", "round5"]
BOUNDS = {"alpha": (0, 3), "beta": (0, 3), "sigma": (0.05, 5), "rho_prior": (0, 0.9), "rho_evidence": (0, 0.9),
          "rho_half": (0, 0.9), "epsilon": (0, 0.6), "round10": (0, 1), "round5": (0, 1)}


def logit(p):
    return np.log(p) - np.log1p(-p)


class Trials:
    """Powell trials as arrays: observed bin, prior, true rate, average-person answer, event."""

    def __init__(self, t: pd.DataFrame):
        self.subject = t["subject_id"].to_numpy()
        self.event = t["event"].to_numpy()
        self.r = t["response_bin"].to_numpy().astype(int)
        self.lp = logit(np.clip(t["prior"].to_numpy(float), 1e-6, 1 - 1e-6))       # as llo_strategy_mix
        self.lr = logit(t["true_base_rate"].to_numpy(float))
        self.lb = logit(np.clip(t["reported_average_chance"].to_numpy(float), B1_CLIP, 1 - B1_CLIP))
        self.prior_val = np.clip(t["prior"].to_numpy(float), 1e-6, 1 - 1e-6)   # as llo_strategy_mix
        self.rate_val = t["true_base_rate"].to_numpy(float)
        ev = pd.Series(self.lb).groupby(self.event)
        self.ev_mean = ev.transform("mean").to_numpy()
        self.ev_var = ev.transform("var").to_numpy()
        # Rounding weights: P(observed bin r | report in bin r + o), for none / to 5 / to 10.
        b = self.r[:, None] + OFFS[None, :]
        ok = (b >= 0) & (b < K)
        self.bins, self.ok = np.clip(b, 0, K - 1), ok
        near5 = (np.abs(OFFS) <= 2)[None, :] & (self.r % 5 == 0)[:, None]
        d10 = np.abs(OFFS)[None, :]
        near10 = np.where(d10 < 5, 1.0, np.where(d10 == 5, 0.5, 0.0)) * (self.r % 10 == 0)[:, None]
        # Ties at the ends: bins 0 and 100 are multiples, so only interior half-weights apply.
        self.w_none = (OFFS == 0)[None, :] * ok
        self.w5 = near5 * ok
        self.w10 = near10 * ok

    def __len__(self):
        return len(self.r)


def evidence(tr: Trials, sigma: float, variant: str):
    """Mean of the evidence term's log LR and its extra variance (per unit β²)."""
    if variant != "latent":
        return tr.lr - tr.lb, np.zeros(len(tr))
    s2 = np.maximum(tr.ev_var - sigma ** 2, 0.05)
    lam = s2 / (s2 + sigma ** 2)
    m = tr.ev_mean + lam * (tr.lb - tr.ev_mean)
    return tr.lr - m, lam * sigma ** 2


def spike(values: np.ndarray, bins: np.ndarray) -> np.ndarray:
    """Mass of a point answer at `values` (0-1) in each window bin, split between the nearest whole percents."""
    v = np.clip(values, 0, 1) * (K - 1)
    lo = np.clip(np.floor(v).astype(int), 0, K - 2)
    frac = v - lo
    return np.where(bins == lo[:, None], 1 - frac[:, None], 0.0) + np.where(bins == lo[:, None] + 1, frac[:, None], 0.0)


def trial_lik(tr: Trials, p: dict, variant: str, idx=None, alpha=None, beta=None, ev=None) -> np.ndarray:
    """Probability of each observed answer. `alpha`/`beta` may be arrays (broadcast over trials);
    `ev` is a precomputed `evidence(tr, p["sigma"], variant)`."""
    sl = slice(None) if idx is None else idx
    a = p["alpha"] if alpha is None else alpha
    b = p["beta"] if beta is None else beta
    mllr, v = evidence(tr, p["sigma"], variant) if ev is None else ev
    mllr, v = mllr[sl], v[sl]
    bins = tr.bins[sl]
    mu = a * tr.lp[sl] + b * mllr
    sd = np.sqrt(p["sigma"] ** 2 + b ** 2 * v)
    shares = np.array([p["rho_prior"], p["rho_evidence"], p["rho_half"]])
    if shares.sum() > 0.95:
        shares = shares * (0.95 / shares.sum())
    integ = ndtr((ZEDGE[bins + 1] - mu[:, None]) / sd[:, None]) - ndtr((ZEDGE[bins] - mu[:, None]) / sd[:, None])
    probs = (1 - shares.sum()) * integ
    ev_val = 1 / (1 + np.exp(-(tr.lr - tr.lb)[sl])) if variant == "urn" else tr.rate_val[sl]
    for s, val in zip(shares, (tr.prior_val[sl], ev_val, np.full(len(bins), 0.5))):
        if s > 0:
            probs = probs + s * spike(val, bins)
    probs = (1 - p["epsilon"]) * probs + p["epsilon"] / K
    r10, r5 = p["round10"], p["round5"]
    w = (1 - r10) * (1 - r5) * tr.w_none[sl] + (1 - r10) * r5 * tr.w5[sl] + r10 * tr.w10[sl]
    return np.maximum((w * probs).sum(1), FLOOR)


def fit_population(tr: Trials, variant: str, starts: list[dict]) -> tuple[dict, float]:
    """Pooled maximum likelihood ("representative agent"), as the study fits of the 30-item model."""
    lo = np.array([BOUNDS[k][0] for k in POP])
    hi = np.array([BOUNDS[k][1] for k in POP])

    def nll(x):
        return -np.log(trial_lik(tr, dict(zip(POP, x)), variant)).sum()
    best = None
    for s in starts:
        x0 = np.clip([s[k] for k in POP], lo + 1e-4, hi - 1e-4)
        res = minimize(nll, x0, method="L-BFGS-B", bounds=list(zip(lo, hi)))
        if best is None or res.fun < best.fun:
            best = res
    return dict(zip(POP, best.x)), float(best.fun)


# ----------------------------------------------------------------------------- per-person scores

A_GRID = np.linspace(0.4, 1.6, 49)
B_GRID = np.linspace(0.0, 3.0, 121)


class Grid:
    """Log-likelihood on the (α, β) grid, summed within each person and event: (people, events, α, β)."""

    def __init__(self, ll: np.ndarray, people: np.ndarray, events: np.ndarray):
        self.ll, self.people, self.events = ll, people, events

    def sums(self, events) -> np.ndarray:
        """Per-person log-likelihood over the given events: (people, α grid, β grid)."""
        return self.ll[:, np.isin(self.events, list(events))].sum(1, dtype=np.float64)


def grid_loglik(tr: Trials, p: dict, variant: str) -> Grid:
    """Grid log-likelihood with the population's other parameters fixed."""
    pc, people = pd.factorize(tr.subject)
    ec, events = pd.factorize(tr.event)
    out = np.zeros((len(people), len(events), len(A_GRID), len(B_GRID)), dtype=np.float32)
    for j, b in enumerate(B_GRID):
        for i, a in enumerate(A_GRID):
            np.add.at(out[:, :, i, j], (pc, ec), np.log(trial_lik(tr, p, variant, alpha=a, beta=b)))
    return Grid(out, np.asarray(people), np.asarray(events))


def log_prior(h: np.ndarray) -> np.ndarray:
    """(α grid, β grid) log density of independent normals with h = (μ_α, log τ_α, μ_β, log τ_β)."""
    la = -0.5 * ((A_GRID - h[0]) / np.exp(h[1])) ** 2 - h[1]
    lb = -0.5 * ((B_GRID - h[2]) / np.exp(h[3])) ** 2 - h[3]
    lp = la[:, None] + lb[None, :]
    return lp - logsumexp(lp)


def fit_spread(S: np.ndarray, p: dict) -> np.ndarray:
    """Between-person means and spreads of (α, β) by marginal likelihood on the grid (empirical Bayes)."""
    def nml(h):
        return -logsumexp(S + log_prior(h)[None], axis=(1, 2)).sum()
    h0 = np.array([p["alpha"], np.log(0.1), p["beta"], np.log(0.3)])
    return minimize(nml, h0, method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-4, "maxiter": 2000}).x


def eap_beta(S: np.ndarray, h: np.ndarray) -> np.ndarray:
    post = S + log_prior(h)[None]
    post = np.exp(post - post.max(axis=(1, 2), keepdims=True))
    post /= post.sum(axis=(1, 2), keepdims=True)
    return (post.sum(1) * B_GRID[None]).sum(1)


def split_half(g: Grid, h: np.ndarray, events, n: int, rng) -> float:
    """Mean Spearman-Brown split-half of the β score over random half-splits of the events."""
    ev, vals = np.array(sorted(events)), []
    for _ in range(n):
        a = rng.permutation(ev)[: len(ev) // 2]
        x = pd.Series(eap_beta(g.sums(a), h))
        y = pd.Series(eap_beta(g.sums(np.setdiff1d(ev, a)), h))
        rho = x.rank().corr(y.rank())
        r = 2 * np.sin(np.pi * rho / 6)
        vals.append(2 * r / (1 + r))
    return float(np.mean(vals))


# ------------------------------------------------- per-person shortcut shares (the planned scoring)

SHARES = ["rho_prior", "rho_evidence", "rho_half"]
PERSON = ["alpha", "beta"] + SHARES
FAR, EXACT, MIN_SD = 0.05, 0.005, 0.01


def share_spreads(tr: Trials, t: pd.DataFrame) -> dict[str, float]:
    """Between-person sd of each shortcut share, sqrt(ICC × rate × (1 − rate)), as the planned scoring sets it.

    As in main_probability_reliability.shortcut_flags, a shortcut counts only on trials where its answer is more
    than 5 points from the other two; the evidence-only answer here is the stated rate.
    """
    prior, rate, resp = tr.prior_val, tr.rate_val, t["response"].to_numpy(float)
    far = lambda a, b: np.abs(a - b) > FAR
    cases = {"rho_prior": (far(prior, rate) & far(prior, 0.5), prior),
             "rho_evidence": (far(rate, prior) & far(rate, 0.5), rate),
             "rho_half": (far(prior, 0.5) & far(rate, 0.5), np.full(len(prior), 0.5))}
    out = {}
    for k, (ok, val) in cases.items():
        x = pd.Series(np.abs(resp - val) <= EXACT)[ok]
        r = float(x.mean())
        icc = icc_binary(x, pd.Series(tr.subject)[ok])
        out[k] = max(float(np.sqrt(max(icc, 0.0) * r * (1 - r))), MIN_SD)
    return out


def person_map(tr: Trials, p: dict, variant: str, prior: dict, idx: np.ndarray, ev) -> float:
    """β of one person: MAP of (α, β, three shares) on the trials `idx`, other parameters at population values.

    `prior` maps each of PERSON to (centre, sd): normal priors, as the study spreads in main_probability_beta_test.
    """
    mu = np.array([prior[k][0] for k in PERSON])
    sd = np.array([prior[k][1] for k in PERSON])

    def nlp(x):
        q = {**p, **dict(zip(PERSON, x))}
        return -np.log(trial_lik(tr, q, variant, idx=idx, ev=ev)).sum() + 0.5 * (((x - mu) / sd) ** 2).sum()
    res = minimize(nlp, mu, method="L-BFGS-B", bounds=[BOUNDS[k] for k in PERSON])
    return float(res.x[1])


def _split_job(args) -> float:
    tr, p, variant, prior, ev, halves = args
    est = []
    for evs in halves:
        rows = []
        for person in np.unique(tr.subject):
            idx = np.flatnonzero((tr.subject == person) & np.isin(tr.event, evs))
            rows.append(person_map(tr, p, variant, prior, idx, ev))
        est.append(pd.Series(rows))
    rho = est[0].rank().corr(est[1].rank())
    r = 2 * np.sin(np.pi * rho / 6)
    return 2 * r / (1 + r)


def split_half_shares(tr: Trials, p: dict, variant: str, prior: dict, events, n: int, rng, pool) -> float:
    """Mean Spearman-Brown split-half of β with each person's shortcut shares estimated."""
    ev_all = np.array(sorted(events))
    ev = evidence(tr, p["sigma"], variant)
    jobs = []
    for _ in range(n):
        a = rng.permutation(ev_all)[: len(ev_all) // 2]
        jobs.append((tr, p, variant, prior, ev, (a, np.setdiff1d(ev_all, a))))
    return float(np.mean(list(pool.map(_split_job, jobs))))


def scores_shares(tr: Trials, p: dict, variant: str, prior: dict, events) -> pd.Series:
    ev = evidence(tr, p["sigma"], variant)
    people = np.unique(tr.subject)
    return pd.Series([person_map(tr, p, variant, prior, np.flatnonzero((tr.subject == s) & np.isin(tr.event, list(events))), ev)
                      for s in people], index=people)
