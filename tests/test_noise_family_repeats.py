import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import logsumexp

spec = importlib.util.spec_from_file_location(
    "nf", Path(__file__).resolve().parents[1] / "scripts" / "noise_family_repeats.py")
nf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nf)


@pytest.mark.parametrize("family", nf.FAMILIES)
@pytest.mark.parametrize("grain", [None, 10])
def test_value_probabilities_sum_to_one(family, grain):
    raw = nf.start(family, grain)
    theta, rho, eps, h = nf.unpack(family, raw, grain)
    p = nf.value_probs(family, theta, 1.0, h, eps, grain)
    assert np.allclose(p.sum(0), 1, atol=1e-8)
    if grain:
        assert np.all(p[nf.VALUES % grain != 0] == 0)


def _cells(y, grain=None):
    y = np.array(y)
    n = (y >= 0).sum(1)
    return nf.Cells(y, np.zeros(len(y), int), n, np.arange(len(y)), np.array([0.0]), grain)


def test_loo_is_conditional_predictive():
    cells = _cells([[50, 50], [30, 40], [90, 85]])
    raw = nf.start("beta", None)
    w = np.full(len(nf.MU), 1 / len(nf.MU))
    sc = nf.loo_scores("beta", raw, w, cells)
    full = logsumexp(nf.cell_loglik("beta", raw, cells) + np.log(w), axis=1)
    first = logsumexp(nf.cell_loglik("beta", raw, _cells([[50, -1], [30, -1], [90, -1]])) + np.log(w), axis=1)
    second = logsumexp(nf.cell_loglik("beta", raw, _cells([[50, -1], [40, -1], [85, -1]])) + np.log(w), axis=1)
    assert np.allclose(sc, (full - second) + (full - first))


def test_copy_only_helps_identical_answers():
    raw = nf.start("logitnorm", None)
    same = nf.cell_loglik("logitnorm", raw, _cells([[40, 40]]))
    raw_nocopy = raw.copy()
    raw_nocopy[nf.n_noise("logitnorm")] = -30
    no_copy = nf.cell_loglik("logitnorm", raw_nocopy, _cells([[40, 40]]))
    assert np.all(same > no_copy)


def test_test_recovers_logit_normal_noise():
    rng = np.random.default_rng(3)
    n = 250
    mu = rng.uniform(0.03, 0.97, n)
    rows = []
    for i in range(n):
        for t in range(3):
            x = 1 / (1 + np.exp(-(np.log(mu[i] / (1 - mu[i])) + rng.normal(0, 0.6))))
            rows.append({"subject_id": f"s{i}", "trial": t, "prior_objective": 0.5, "log_lr": 0.0,
                         "posterior_reported": round(x, 2)})
    cells = nf.cells_from_frame(pd.DataFrame(rows), None)
    fits = {f: nf.fit(f, cells) for f in ("beta", "logitnorm", "general")}
    assert fits["logitnorm"][2] < fits["beta"][2]
    assert fits["general"][2] <= fits["beta"][2] + 0.05      # general contains Beta (a = 1)
    assert nf.exponent(fits["general"][0]) > 1.5


def test_extreme_heaping_parameters_stay_finite():
    raw = nf.start("beta", None)
    raw[-2:] = [800.0, 900.0]
    _, _, _, h = nf.unpack("beta", raw, None)
    assert np.all(np.isfinite(h)) and np.isclose(h.sum(), 1)
