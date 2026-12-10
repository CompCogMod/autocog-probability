"""The M1-M6 recovery simulation: noise generators and likelihoods."""

import sys
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from scipy.stats import norm

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts import design_conservatism_distortion as cd  # noqa: E402
from scripts import recover_conservatism_models as rc  # noqa: E402


def test_noise_levels_hit_their_target_sd():
    rng = np.random.default_rng(0)
    for level, sd in rc.TARGET_SD.items():
        phi = rc.noise_level("Beta", level)
        assert np.isclose(rng.beta(phi / 2, phi / 2, 200000).std(), sd, atol=0.002)
        sig = rc.noise_level("logit-normal", level)
        assert np.isclose(expit(rng.normal(0, sig, 200000)).std(), sd, atol=0.002)


def test_mean_centring_puts_the_mean_report_near_the_model():
    rng = np.random.default_rng(1)
    for mu in (0.6, 0.8, 0.95):
        for sig in (0.5, 1.0):
            y = expit(rng.normal(rc.ln_location(mu, sig), sig, 400000))
            assert abs(y.mean() - mu) < 0.006


def _check_loglik(family, noise, sig_of_item):
    items = rc.design()
    rng = np.random.default_rng(2)
    y = np.round(rng.uniform(0.02, 0.98, (7, len(items))), 2)
    data = rc.to_data(items, y)
    grid = cd.Grid(("alpha", "lam", "beta"), {"alpha": 4, "lam": 3, "beta": 3})
    ll = rc.loglik(grid, data, family, noise)
    c = 17
    v = grid.val
    mu = cd.report_mean(v["alpha"][c], 1.0, v["lam"][c], items["prior"].to_numpy(), items["ell"].to_numpy(), v["beta"][c])
    yc = np.clip(y, cd.Y_CLIP, 1 - cd.Y_CLIP)
    sig = sig_of_item(items["ell"].to_numpy())
    ref = (norm.logpdf(logit(yc), rc.ln_location(mu, sig), sig) - np.log(yc) - np.log1p(-yc)).sum(axis=1)
    assert np.allclose(ll[c], ref)


def test_logit_normal_loglik_matches_direct_density():
    _check_loglik("logit-normal", [np.log(0.7)], lambda ell: np.full_like(ell, 0.7))


def test_rising_noise_loglik_matches_direct_density():
    _check_loglik("logit-normal, rising", [np.log(0.5), 0.3], lambda ell: 0.5 * np.maximum(np.abs(ell), rc.S_FLOOR) ** 0.3)


def test_beta_loglik_agrees_with_the_design_simulation():
    items = rc.design()
    y = np.round(np.random.default_rng(3).uniform(0.02, 0.98, (5, len(items))), 2)
    grid = cd.Grid(("alpha", "lam"), {"alpha": 5, "lam": 4})
    unit = np.repeat(np.arange(5), len(items))
    ref = cd.loglik(grid, cd.aggregate(np.tile(items["prior"], 5), np.tile(items["ell"], 5), y.ravel(), unit), 9.0)
    assert np.allclose(rc.loglik(grid, rc.to_data(items, y), "Beta", [np.log(9.0)]), ref)


def test_rounded_condition_reports_sit_on_its_steps():
    pop = {"free": ("alpha", "lam"), "m": {"alpha": 0.0, "lam": 2.0}, "tau": {"alpha": 0.3, "lam": 0.5}}
    items, y, z = rc.simulate(pop, "Beta, rounded, 3% random", "as fitted", 300, 1, 2)
    pct = np.round(y * 100).astype(int)
    on5 = (pct % 5 == 0).mean()
    assert y.shape == (300, len(items)) and set(z) == {"alpha", "lam"}
    assert 0.55 < on5 < 0.75   # 10- and 5-point steps, plus 1-point reports that land on a multiple of 5


def test_unrounded_reports_and_clip_option():
    pop = rc.generating_populations()["Bayes (M1)"]
    items, y, _ = rc.simulate(pop, "Beta", "as fitted", 50, 1, 2, whole_percent=False)
    assert np.mean(np.isclose(y * 100, np.round(y * 100))) < 0.05
    _, yr, _ = rc.simulate(pop, "Beta", "as fitted", 50, 1, 2)
    assert np.allclose(yr, np.round(y * 100) / 100)   # same draws, rounded
    d = rc.to_data(items, y, clip=1e-6)
    assert np.exp(d.sly).min() >= 1e-6 and np.exp(d.sly).min() < cd.Y_CLIP


def test_interval_probabilities_match_the_cdfs():
    from scipy.stats import beta as beta_dist
    mu, lo, hi = np.array([0.03, 0.5, 0.97, 0.99]), np.array([0.0, 0.015, 0.975, 0.995]), np.array([0.005, 0.025, 0.985, 1.0])
    ref = np.log(beta_dist.cdf(hi, mu * 12, (1 - mu) * 12) - beta_dist.cdf(lo, mu * 12, (1 - mu) * 12))
    assert np.allclose(rc.interval_logp("Beta", mu, 12.0, lo, hi), ref)
    loc = rc.ln_location(mu, 0.6)
    with np.errstate(divide="ignore"):
        ref = np.log(norm.cdf(logit(hi), loc, 0.6) - norm.cdf(logit(lo), loc, 0.6))
    assert np.allclose(rc.interval_logp("LN", mu, 0.6, lo, hi), ref)


def _censored_check(family, noise, sig):
    """Censored loglik = density for middle reports + interval probability for reports within EDGE points of the ends."""
    items = rc.design()
    rng = np.random.default_rng(4)
    y = np.round(rng.uniform(0, 1, (6, len(items))), 2)
    y[:, :8] = rng.choice([0.0, 0.01, 0.02, 0.98, 0.99, 1.0], (6, 8))
    data = rc.to_data(items, y, ends="censored")
    grid = cd.Grid(("alpha", "lam"), {"alpha": 4, "lam": 3})
    ll = rc.loglik(grid, data, family, noise)
    c = 7
    mu = cd.report_mean(grid.val["alpha"][c], 1.0, grid.val["lam"][c], items["prior"].to_numpy(), items["ell"].to_numpy(), 1.0)
    from scipy.stats import beta as beta_dist
    r = np.round(y * 100)
    edge = (r <= rc.EDGE) | (r >= 100 - rc.EDGE)
    lo, hi = np.clip((r - 0.5) / 100, 0, 1), np.clip((r + 0.5) / 100, 0, 1)
    muf = np.broadcast_to(mu, y.shape)
    if family == "Beta":
        dens = beta_dist.logpdf(y, muf * sig, (1 - muf) * sig)
    else:
        loc = rc.ln_location(muf, sig)
        yc = np.clip(y, 1e-9, 1 - 1e-9)
        dens = norm.logpdf(logit(yc), loc, sig) - np.log(yc) - np.log1p(-yc)
    with np.errstate(invalid="ignore", divide="ignore"):
        ref = np.where(edge, rc.interval_logp(family, muf, sig, lo, hi), dens).sum(axis=1)
    assert edge.sum() > 40 and np.allclose(ll[c], ref)


def test_censored_beta_loglik():
    _censored_check("Beta", [np.log(12.0)], 12.0)


def test_censored_logit_normal_loglik():
    _censored_check("logit-normal", [np.log(0.6)], 0.6)
