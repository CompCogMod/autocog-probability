"""The conservatism-versus-distortion design model: likelihood, mean rule and Fisher information."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import integrate
from scipy.special import expit, logit
from scipy.stats import beta as beta_dist

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts import design_conservatism_distortion as cd  # noqa: E402


def test_unit_weights_and_no_distortion_give_bayes():
    prior, ell = np.array([0.1, 0.3, 0.5, 0.8]), np.array([1.2, -0.4, 0.85, 0.0])
    assert np.allclose(cd.report_mean(1.0, 1.0, 1.0, prior, ell), expit(logit(prior) + ell))
    # Distortion pulls toward 50%: lambda * Bayes + (1 - lambda) / 2.
    assert np.allclose(cd.report_mean(1.0, 1.0, 0.8, prior, ell), 0.8 * expit(logit(prior) + ell) + 0.1)


def test_strength_dependent_update():
    prior, ell = np.array([0.1, 0.3, 0.5, 0.8]), np.array([1.2, -0.4, 0.85, 0.0])
    # beta = 1 is the one-weight form with alpha = k ...
    assert np.allclose(cd.report_mean(0.7, 1.0, 1.0, prior, ell, 1.0), expit(logit(prior) + 0.7 * ell))
    # ... and otherwise g = sign(ell) k S^beta, with no update when S = 0.
    g = np.sign(ell) * 0.9 * np.abs(ell) ** 0.6
    assert np.allclose(cd.report_mean(0.9, 1.0, 1.0, prior, ell, 0.6), expit(logit(prior) + g))
    assert cd.update(0.9, 0.6, 0.0) == 0.0


def test_grid_loglik_matches_scipy():
    rng = np.random.default_rng(1)
    n = 60
    prior = rng.choice([0.2, 0.5, 0.7], n)
    ell = rng.choice([-1.1, 0.0, 0.4, 1.4], n)
    y = rng.integers(0, 101, n) / 100
    unit = np.repeat(np.arange(6), 10)
    grid = cd.Grid(cd.NAMES, {"alpha": 4, "gamma": 3, "lam": 5, "beta": 3})
    ll = cd.loglik(grid, cd.aggregate(prior, ell, y, unit), 12.0)
    c = 101
    mu = cd.report_mean(grid.val["alpha"][c], grid.val["gamma"][c], grid.val["lam"][c], prior, ell, grid.val["beta"][c])
    yc = np.clip(y, cd.Y_CLIP, 1 - cd.Y_CLIP)
    ref = np.bincount(unit, beta_dist.logpdf(yc, mu * 12.0, (1 - mu) * 12.0))
    assert np.allclose(ll[c], ref)


def test_grid_prior_is_normalised():
    grid = cd.Grid(cd.NAMES, {"alpha": 7, "gamma": 5, "lam": 6, "beta": 4})
    lp = grid.log_prior({"alpha": 0.0, "gamma": 0.1, "lam": 2.0, "beta": -0.2}, {"alpha": 0.5, "gamma": 0.3, "lam": 1.0, "beta": 0.3})
    assert np.isclose(np.exp(lp).sum(), 1.0)


def test_mean_gradient_matches_finite_differences():
    a, g, lam, b, prior = 0.7, 1.2, 0.85, 0.6, 0.3
    h = 1e-6
    z0 = np.array([np.log(a), np.log(g), logit(lam), np.log(b)])
    for ell in (1.1, -2.3, 0.4):
        grad = cd.mean_gradient(a, g, lam, prior, ell, b)
        f = lambda z: cd.report_mean(np.exp(z[0]), np.exp(z[1]), expit(z[2]), prior, ell, np.exp(z[3]))
        num = [(f(z0 + h * e) - f(z0 - h * e)) / (2 * h) for e in np.eye(4)]
        assert np.allclose(grad, num, atol=1e-7)


def test_beta_information_about_the_mean():
    mu, phi, h = 0.3, 15.0, 1e-5

    def score_sq(y):
        d = (beta_dist.logpdf(y, (mu + h) * phi, (1 - mu - h) * phi) - beta_dist.logpdf(y, (mu - h) * phi, (1 - mu + h) * phi)) / (2 * h)
        return d ** 2 * beta_dist.pdf(y, mu * phi, (1 - mu) * phi)

    num, _ = integrate.quad(score_sq, 1e-12, 1 - 1e-12, limit=200)
    assert np.isclose(cd.info_mu(mu, phi), num, rtol=1e-4)


def test_greedy_selection_respects_length_and_repeats():
    free = ("alpha", "gamma", "lam", "beta")
    pops = {"A": {"free": free, "m": {"alpha": 0.0, "gamma": 0.2, "lam": 1.4, "beta": -0.3},
                  "tau": {"alpha": 0.6, "gamma": 0.3, "lam": 0.6, "beta": 0.25}, "phi": 5.0}}
    cands = cd.candidate_grid([0.2, 0.5, 0.8], [0.6, 0.8, 0.97])
    chosen = cd.greedy_select(cands, pops, ("alpha", "lam"), np.random.default_rng(0), n_people=50)
    assert len(chosen) == cd.N_TRIALS
    assert chosen.groupby(["prior", "ell"]).size().max() <= cd.MAX_REPEATS
    # Reliability is per parameter, averaged over people.
    people = cd.draw_people(pops["A"], 50, np.random.default_rng(1))
    info = cd.item_information(cands, people, free, 5.0)
    tau2 = np.array([0.36, 0.09, 0.36, 0.0625])
    rel = cd.fisher_reliability(info.sum(axis=1), np.diag(1 / tau2), tau2)
    assert rel.shape == (4,) and np.all((rel > 0) & (rel < 1))


def test_noise_calibration_takes_the_first_crossing():
    # Simulated split-half is noisy in phi: interpolate at the first value below the target.
    sims = [0.78, 0.72, 0.73, 0.70, 0.62, 0.60]
    c = cd.calibrate_scale(sims, 0.65)
    assert cd.PHI_SCALES[4] < c < cd.PHI_SCALES[3]
    assert cd.calibrate_scale(sims, 0.80) == 1.0
    assert cd.calibrate_scale(sims, 0.50) == cd.PHI_SCALES[-1]


def test_fit_by_strength_predicts_trials_beyond_the_fit():
    # The strength check runs end to end and marks bins beyond the fitted range.
    rng = np.random.default_rng(2)
    n_people, prior = 8, 0.5
    ells = np.tile([0.4, 1.2, 1.7, 2.5], 6)
    rows = []
    for p in range(n_people):
        mu = cd.report_mean(0.8, 1.0, 0.9, prior, ells, 0.7)
        y = np.round(rng.beta(mu * 20, (1 - mu) * 20), 2)
        rows += [{"source": "S", "subject_id": f"p{p}", "unit": p, "prior": prior, "log_lr": l, "response": r}
                 for l, r in zip(ells, y)]
    t = pd.DataFrame(rows)
    pop = {"source": "S", "model": "M6", "free": ("alpha", "lam", "beta"), "phi": 20.0,
           "m": {"alpha": np.log(0.8), "lam": 2.2, "beta": np.log(0.7)}, "tau": {"alpha": 0.3, "lam": 0.5, "beta": 0.2}}
    out = cd.fit_by_strength(t[t["log_lr"] <= 1.75], t, pop, "capped")
    assert out["trials"].sum() == len(t)
    assert list(out["within_fit"]) == [True, True, True, False]
    assert out[["pred_mean", "pred_97"]].notna().all().all()
