"""The personal-risk scoring model reduces to llo_strategy_mix, and its latent base rate behaves as intended."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts import personal_risk_mixture as pm  # noqa: E402
from src.probability_updating.data import stimulus_from_frame  # noqa: E402
from src.probability_updating.fit import ReportModel, trial_log_lik  # noqa: E402
from src.theory import Theory  # noqa: E402

PARAMS = {"alpha": 0.95, "beta": 0.7, "sigma": 0.6, "rho_prior": 0.2, "rho_evidence": 0.1, "rho_half": 0.05,
          "epsilon": 0.05, "round10": 0.1, "round5": 0.4}


def _trials(n=400, seed=0):
    rng = np.random.default_rng(seed)
    prior = rng.integers(0, 101, n) / 100
    rate = rng.integers(1, 100, n) / 100
    avg = rng.integers(0, 101, n) / 100
    llr = pm.logit(rate) - pm.logit(np.clip(avg, pm.B1_CLIP, 1 - pm.B1_CLIP))
    t = pd.DataFrame({"subject_id": np.repeat(np.arange(n // 20), 20), "event": np.tile(np.arange(1, 21), n // 20),
                      "prior": prior, "true_base_rate": rate, "reported_average_chance": avg, "log_lr": llr,
                      "response_bin": rng.integers(0, 101, n), "prior_is_objective": 0.0, "n_signals": 1.0,
                      "signal_dir": np.sign(llr)})
    lo = pm.logit(np.clip(prior, 1e-6, 1 - 1e-6))
    t["bayes"] = 1 / (1 + np.exp(-(lo + llr)))
    return t


def test_urn_variant_matches_llo_strategy_mix():
    t = _trials()
    th = Theory.from_yaml(_ROOT / "theories" / "probability_updating" / "llo_strategy_mix.yaml")
    ref = trial_log_lik(th, PARAMS, stimulus_from_frame(t), t["response_bin"].to_numpy(), ReportModel(step=1, rounding=True))
    mine = np.log(pm.trial_lik(pm.Trials(t), PARAMS, "urn"))
    assert np.allclose(ref, mine, atol=1e-9)


def test_answer_probabilities_sum_to_one():
    t = _trials(n=20)
    t = t.loc[t.index.repeat(101)].reset_index(drop=True)
    t["response_bin"] = np.tile(np.arange(101), 20)
    for v in ("urn", "face", "latent"):
        p = pm.trial_lik(pm.Trials(t), PARAMS, v).reshape(20, 101).sum(1)
        assert np.allclose(p, 1.0, atol=1e-9), v


def test_latent_base_rate_shrinks_toward_event_mean():
    tr = pm.Trials(_trials())
    m_face, v_face = pm.evidence(tr, 0.6, "face")
    m_lat, v_lat = pm.evidence(tr, 0.6, "latent")
    assert np.all(v_face == 0) and np.all(v_lat > 0)
    # The latent belief lies between the answer and the event mean.
    belief = tr.lr - m_lat
    lo, hi = np.minimum(tr.lb, tr.ev_mean), np.maximum(tr.lb, tr.ev_mean)
    assert np.all((belief >= lo - 1e-12) & (belief <= hi + 1e-12))
