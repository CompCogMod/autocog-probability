"""Probability-updating domain: theory contract, experiment simulation, and fitting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.probability_updating.data import COMBINED, GRID, N_BINS, load_trials, stimulus_from_frame
from src.probability_updating.experiment import ProbabilityUpdatingExperiment
from src.probability_updating.fit import fit_theory, parameter_bounds
from src.theory import Theory

THEORY_DIR = Path(__file__).resolve().parents[1] / "theories" / "probability_updating"
THEORY_PATHS = sorted(THEORY_DIR.glob("*.yaml"))


def _design() -> ProbabilityUpdatingExperiment:
    return ProbabilityUpdatingExperiment(
        trial_priors=[0.2, 0.5, 0.8, 0.5],
        trial_p_signal_h=[0.7, 0.9, 0.3, 0.6],
        trial_p_signal_not_h=[0.3, 0.1, 0.7, 0.4],
        trial_n_signals=[1, 2, 1, 1],
    )


def _batch(n: int = 40, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    prior = rng.uniform(0.05, 0.95, n)
    llr = rng.normal(0, 1.5, n)
    bayes = 1 / (1 + np.exp(-(np.log(prior / (1 - prior)) + llr)))
    return {"prior": prior, "prior_is_objective": np.ones(n), "log_lr": llr,
            "n_signals": np.ones(n), "signal_dir": np.sign(llr), "bayes": bayes}


def _mid_params(theory: Theory) -> dict[str, float]:
    return {k: lo + 0.3 * (hi - lo) for k, (lo, hi) in parameter_bounds(theory).items()}


def test_seed_theories_exist():
    assert {p.stem for p in THEORY_PATHS} >= {
        "bayes_noise", "llo_bias", "weak_strong_evidence", "linear_compression", "bayesian_sampler"}


@pytest.mark.parametrize("path", THEORY_PATHS, ids=lambda p: p.stem)
def test_theory_contract_scalar_and_batch(path):
    theory = Theory.from_yaml(path)
    params = _mid_params(theory)
    stim = _batch()
    batch = theory.predict(params, stim, None)
    assert batch.shape == (40, N_BINS)
    assert np.allclose(batch.sum(axis=1), 1.0)
    assert (batch >= 0).all()
    for i in (0, 7, 39):
        one = theory.predict(params, {k: float(v[i]) for k, v in stim.items()}, None)
        assert one.shape == (N_BINS,)
        assert np.allclose(one, batch[i])
    assert 0 <= theory.policy(batch[0]) < N_BINS


def test_llo_with_unit_weights_is_bayes_noise():
    llo = Theory.from_yaml(THEORY_DIR / "llo_bias.yaml")
    bn = Theory.from_yaml(THEORY_DIR / "bayes_noise.yaml")
    stim = _batch()
    a = llo.predict({"alpha": 1.0, "beta": 1.0, "sigma": 0.4, "epsilon": 0.05}, stim, None)
    b = bn.predict({"sigma": 0.4, "epsilon": 0.05}, stim, None)
    assert np.allclose(a, b)


def test_bayes_noise_peaks_at_bayes():
    bn = Theory.from_yaml(THEORY_DIR / "bayes_noise.yaml")
    stim = _batch()
    probs = bn.predict({"sigma": 0.05, "epsilon": 0.0}, stim, None)
    assert np.all(np.abs(probs.argmax(axis=1) - np.rint(stim["bayes"] * 100)) <= 1)


def test_sampler_mean_shrinks_toward_half():
    bs = Theory.from_yaml(THEORY_DIR / "bayesian_sampler.yaml")
    stim = _batch()
    N, b = 10.0, 1.0
    probs = bs.predict({"N": N, "d": b / (N + 2 * b), "tau": 0.005, "epsilon": 0.0}, stim, None)
    expected = (N * stim["bayes"] + b) / (N + 2 * b)
    assert np.allclose(probs @ GRID, expected, atol=0.01)


def test_memory_index_sampler_conservatism_grows_with_evidence_strength():
    th = Theory.from_yaml(THEORY_DIR / "memory_index_sampler.yaml")
    p = {"N": 30.0, "a": 1.0, "tau": 0.005, "epsilon": 0.0}
    weights = []
    for llr in (0.4, 1.1, 2.2, 4.6):
        m = th.predict(p, {"prior": 0.5, "log_lr": llr}, None) @ GRID
        weights.append(np.log(m / (1 - m)) / llr)
    assert all(0 < w < 1 for w in weights)                 # likelihoods shrunk toward 1: conservative
    assert all(np.diff(weights) < 0)                        # more so for stronger evidence
    m0 = th.predict(p, {"prior": 0.8, "log_lr": 0.0}, None) @ GRID
    assert abs(m0 - 0.8) < 0.01                             # the prior itself is used exactly
    # a weaker Beta prior on the likelihoods (smaller a) means less shrinkage
    weak = th.predict({**p, "a": 0.2}, {"prior": 0.5, "log_lr": 2.2}, None) @ GRID
    strong = th.predict({**p, "a": 3.0}, {"prior": 0.5, "log_lr": 2.2}, None) @ GRID
    assert weak > strong


def test_experiment_simulate_canonical_columns():
    exp = _design()
    theory = Theory.from_yaml(THEORY_DIR / "bayesian_sampler.yaml")
    df = exp.simulate(theory, n_runs=3)
    assert list(df.columns) == list(ProbabilityUpdatingExperiment.output_columns)
    assert df["subject_id"].nunique() == 3
    assert df["response_bin"].between(0, 100).all()
    assert np.allclose(df["response"], df["response_bin"] / 100)


def test_experiment_rejects_mismatched_lists():
    with pytest.raises(ValueError):
        ProbabilityUpdatingExperiment(trial_priors=[0.5], trial_p_signal_h=[0.7, 0.6],
                                      trial_p_signal_not_h=[0.3], trial_n_signals=[1])


def test_fit_recovers_llo_parameters():
    theory = Theory.from_yaml(THEORY_DIR / "llo_bias.yaml")
    true = {"alpha": 0.6, "beta": 0.5, "sigma": 0.5, "epsilon": 0.05}
    stim = _batch(n=3000, seed=1)
    probs = theory.predict(true, stim, None)
    rng = np.random.default_rng(2)
    bins = np.array([rng.choice(N_BINS, p=p) for p in probs])
    df = pd.DataFrame({**stim, "response_bin": bins, "subject_id": np.arange(len(bins)) % 30})
    fit = fit_theory(theory, df, n_starts=2)
    for k in ("alpha", "beta", "sigma"):
        assert abs(fit.params[k] - true[k]) < 0.08, (k, fit.params)


@pytest.mark.skipif(not COMBINED.exists(), reason="combined dataset not built")
def test_human_data_loads_and_builds_designs():
    trials = load_trials()
    assert trials["response_bin"].between(0, 100).all()
    assert np.isfinite(stimulus_from_frame(trials)["log_lr"]).all()
    exp = ProbabilityUpdatingExperiment.from_trials(trials[trials["group"] == "enke_graeber2023/A_beliefs"])
    assert len(exp.trial_priors) > 10


def _load(stem: str) -> Theory:
    return Theory.from_yaml(THEORY_DIR / f"{stem}.yaml")


@pytest.mark.parametrize("path", THEORY_PATHS, ids=lambda p: p.stem)
def test_theories_carry_factorial_tags(path):
    import yaml
    raw = yaml.safe_load(path.read_text())
    assert raw.get("mean_rule") and raw.get("noise") in {"logodds_gaussian", "probability_gaussian", "sampling"}


@pytest.mark.parametrize("general, gen_params, special, spec_params", [
    # log-odds weighting with unit weights is Bayes, for every noise type
    ("llo_prob_noise", {"alpha": 1.0, "beta": 1.0, "tau": 0.08, "epsilon": 0.05},
     "bayes_prob_noise", {"tau": 0.08, "epsilon": 0.05}),
    ("llo_sampler", {"alpha": 1.0, "beta": 1.0, "N": 7.4, "tau": 0.02, "epsilon": 0.05},
     "bayes_sampler", {"N": 7.4, "tau": 0.02, "epsilon": 0.05}),
    # no compression is Bayes
    ("compression_logodds_noise", {"lam": 1.0, "sigma": 0.6, "epsilon": 0.05},
     "bayes_noise", {"sigma": 0.6, "epsilon": 0.05}),
    ("linear_compression", {"lam": 1.0, "tau": 0.08, "epsilon": 0.05},
     "bayes_prob_noise", {"tau": 0.08, "epsilon": 0.05}),
    # the Bayesian sampler without its Beta(b, b) correction is pure sampling
    ("bayesian_sampler", {"N": 7.4, "d": 0.0, "tau": 0.02, "epsilon": 0.05},
     "bayes_sampler", {"N": 7.4, "tau": 0.02, "epsilon": 0.05}),
    # never taking the repeat-the-prior shortcut is plain log-odds weighting
    ("llo_repeat_prior", {"alpha": 0.8, "beta": 0.6, "sigma": 0.5, "rho": 0.0, "epsilon": 0.05},
     "llo_bias", {"alpha": 0.8, "beta": 0.6, "sigma": 0.5, "epsilon": 0.05}),
    # without the evidence-only and fifty-fifty shortcuts, the strategy mix is repeat-the-prior
    ("llo_strategy_mix", {"alpha": 0.8, "beta": 0.6, "sigma": 0.5, "rho_prior": 0.3, "rho_evidence": 0.0,
                          "rho_half": 0.0, "epsilon": 0.05},
     "llo_repeat_prior", {"alpha": 0.8, "beta": 0.6, "sigma": 0.5, "rho": 0.3, "epsilon": 0.05}),
])
def test_hybrids_nest_their_special_cases(general, gen_params, special, spec_params):
    stim = _batch()
    assert np.allclose(_load(general).predict(gen_params, stim, None),
                       _load(special).predict(spec_params, stim, None), atol=1e-6)


def test_sampling_noise_is_largest_near_half():
    # The signature that separates sampling from constant log-odds noise at matched means.
    stim = {k: np.array(v) for k, v in {"prior": [0.5, 0.97], "prior_is_objective": [1, 1], "log_lr": [0.0, 0.0],
                                        "n_signals": [1, 1], "signal_dir": [0, 0], "bayes": [0.5, 0.97]}.items()}
    probs = _load("bayes_sampler").predict({"N": 10.0, "tau": 0.005, "epsilon": 0.0}, stim, None)
    sd = np.sqrt(probs @ GRID**2 - (probs @ GRID) ** 2)
    assert sd[0] > 2 * sd[1]


def test_snap_matrices_conserve_mass_and_split_ties():
    from src.probability_updating.fit import snap_matrix
    for step in (1, 5, 10):
        m = snap_matrix(step)
        assert np.allclose(m.sum(axis=1), 1.0)
        assert np.all(m[:, np.arange(N_BINS) % step != 0] == 0)
    assert np.isclose(snap_matrix(10)[5, 0], 0.5) and np.isclose(snap_matrix(10)[5, 10], 0.5)


def test_report_model_detects_coarse_scale_and_rounding():
    from src.probability_updating.fit import ReportModel
    coarse = ReportModel.for_data(pd.DataFrame({"response_bin": [0, 10, 30, 100]}))
    fine = ReportModel.for_data(pd.DataFrame({"response_bin": [0, 13, 50, 99]}))
    assert coarse.step == 10 and not coarse.rounding
    assert fine.step == 1 and fine.rounding
    probs = np.full((1, N_BINS), 1.0 / N_BINS)
    m = fine.matrix({"round10": 1.0, "round5": 0.0})
    assert np.allclose((probs @ m)[0, np.arange(N_BINS) % 10 != 0], 0.0)


def test_rounding_stage_removes_sampler_round_number_advantage():
    # Responses piled on multiples of 5 around a Bayesian mean: without a rounding
    # stage a sampler with N=20 (outputs on multiples of 5%) beats log-odds noise for
    # that reason alone; with the shared stage it should lose most of that edge.
    from src.probability_updating.fit import ReportModel
    stim = _batch(n=1500, seed=3)
    rng = np.random.default_rng(4)
    z = np.log(stim["bayes"] / (1 - stim["bayes"])) + rng.normal(0, 0.5, 1500)
    bins = (np.rint(100 / (1 + np.exp(-z)) / 5) * 5).astype(int)
    df = pd.DataFrame({**stim, "response_bin": bins, "subject_id": np.arange(1500) % 30})
    gaps = {}
    for rounding in (False, True):
        rep = ReportModel(step=1, rounding=rounding)
        f_s = fit_theory(_load("bayes_sampler"), df, report=rep, n_starts=2)
        f_n = fit_theory(_load("bayes_noise"), df, report=rep, n_starts=2)
        gaps[rounding] = (f_n.nll - f_s.nll) / len(df)  # > 0: sampler better
    assert gaps[False] > 0.2
    assert gaps[True] < gaps[False] / 3


# --- simulation calibration and the adversarial loop ------------------------

FITS = Path(__file__).resolve().parents[1] / "results" / "probability_updating" / "comparison" / "fits.csv"


def test_reporting_stage_rounds_simulated_responses():
    E = ProbabilityUpdatingExperiment
    old = (E.REPORT_ROUND10, E.REPORT_ROUND5)
    try:
        E.set_reporting(1.0, 0.0)
        exp = _design()
        assert {exp._report(b) for b in (3, 4, 6, 96)} == {0, 10, 100}
        assert {exp._report(5) for _ in range(200)} == {0, 10}  # ties split
        E.set_reporting(0.0, 1.0)
        assert [exp._report(b) for b in (2, 3, 97, 100)] == [0, 5, 95, 100]
        df = _design().simulate(Theory.from_yaml(THEORY_DIR / "llo_bias.yaml"), n_runs=2)
        assert (df["response_bin"] % 5 == 0).all()
        assert "rounded to the nearest multiple of 10%" in E.pretty_print_protocol()
        with pytest.raises(ValueError):
            E.set_reporting(1.5, 0.0)
    finally:
        E.set_reporting(*old)
    assert "rounded" not in E.pretty_print_header() or old != (0.0, 0.0)


@pytest.mark.skipif(not FITS.exists(), reason="comparison fits not built")
def test_calibrated_theories_narrow_ranges_and_keep_predictions(tmp_path):
    from src.probability_updating.calibrate import load_fit_params, reporting_rates, write_calibrated_theories
    params = load_fit_params(FITS)
    r10, r5 = reporting_rates(params)
    assert 0 < r10 < 0.5 and 0 < r5 < 0.5
    written = write_calibrated_theories(THEORY_PATHS, tmp_path, params)
    assert set(written) == {p.stem for p in THEORY_PATHS}
    for stem, path in written.items():
        orig, cal = _load(stem), Theory.from_yaml(path)
        assert orig.predict_source == cal.predict_source
        full, narrow = parameter_bounds(orig), parameter_bounds(cal)
        assert set(full) == set(narrow)
        for k, (lo, hi) in narrow.items():
            assert full[k][0] <= lo <= hi <= full[k][1], (stem, k)
        assert sum(n[1] - n[0] for n in narrow.values()) < sum(f[1] - f[0] for f in full.values())
        p = _mid_params(cal)
        assert np.allclose(orig.predict(p, _batch(), None), cal.predict(p, _batch(), None))


def test_calibration_drops_unidentified_estimates_and_shares_common_ranges(tmp_path):
    from src.probability_updating.calibrate import drop_unidentified, write_calibrated_theories
    theories = {s: _load(s) for s in ("llo_bias", "llo_sampler")}
    variation = pd.DataFrame({"sd_prior_logodds": [0.0, 1.0, 1.0], "sd_log_lr": [1.0, 1.0, 0.0],
                              "n_abs_log_lr": [5, 5, 0]}, index=["fixed_prior", "ok", "fixed_llr"])
    params = pd.DataFrame({
        "group": ["fixed_prior", "ok", "fixed_llr", "ok"],
        "theory": ["llo_sampler", "llo_sampler", "llo_sampler", "llo_bias"],
        "alpha": [1.5, 2.999, 0.9, 0.8], "beta": [0.5, 0.6, 2.4, 0.7], "N": [50.0, 200.0, 20.0, np.nan],
    })
    out = drop_unidentified(params, theories, variation)
    assert np.isnan(out.loc[0, "alpha"])          # every prior the same: alpha not identified
    assert np.isnan(out.loc[1, "alpha"])          # on the fitting bound (3.0)
    assert np.isnan(out.loc[2, "beta"])           # evidence never varies: beta not identified
    assert out.loc[2, "alpha"] == 0.9 and out.loc[3, "alpha"] == 0.8
    assert out.loc[1, "N"] == 200.0               # noise parameters are left alone

    written = write_calibrated_theories([THEORY_DIR / "llo_bias.yaml", THEORY_DIR / "llo_sampler.yaml"],
                                        tmp_path, params, variation=variation, share=True)
    a, b = (parameter_bounds(Theory.from_yaml(written[s])) for s in ("llo_bias", "llo_sampler"))
    for shared in ("alpha", "beta", "epsilon"):
        assert a[shared] == b[shared], shared
    assert 0.8 <= a["alpha"][0] <= a["alpha"][1] <= 0.9


class _SchemaMock:
    """LLM stand-in that answers by requested schema: a fixed design or a fixed metric."""

    def __init__(self):
        import json
        self.exp = json.dumps({"trial_priors": [0.5, 0.5, 0.2, 0.8], "trial_p_signal_h": [0.6, 0.9, 0.7, 0.3],
                               "trial_p_signal_not_h": [0.4, 0.1, 0.3, 0.7], "trial_n_signals": [1, 1, 1, 1],
                               "rationale": "near-50% cells separate sampling from constant log-odds noise"})
        self.metric = json.dumps({"metric": "def metric(data):\n    d = data[data['prior'] == 0.5]\n"
                                            "    return float(d['response'].std())",
                                  "rationale": "response SD where the posterior is near 50%"})
        self.calls = 0

    def chat(self, messages, system, response_schema=None):
        from src.llm import ChatResult
        self.calls += 1
        text = self.exp if response_schema is ProbabilityUpdatingExperiment else self.metric
        parsed = response_schema.model_validate_json(text) if response_schema else None
        return ChatResult(text=text, parsed=parsed, usage={})


def test_design_only_loop_runs_end_to_end(tmp_path, monkeypatch):
    import main_probability_updating as mpu
    monkeypatch.setattr(mpu, "make_client", lambda cfg: _SchemaMock())
    old = (ProbabilityUpdatingExperiment.REPORT_ROUND10, ProbabilityUpdatingExperiment.REPORT_ROUND5)
    try:
        mpu.main(["--design_only", "--n_runs", "10", "--out_path", str(tmp_path), "--llm_model", "mock",
                  *([] if FITS.exists() else ["--no_calibration"])])
    finally:
        ProbabilityUpdatingExperiment.set_reporting(*old)
    run_dir = next(tmp_path.iterdir())
    designs = (run_dir / "designs.md").read_text()
    assert designs.count("## Round 0, proposed by") == 2
    assert "pi_1" in designs and "pi_2" in designs and "Welch p" in designs
    if FITS.exists():
        assert {p.stem for p in (run_dir / "seed_theories").glob("*.yaml")} == {"llo_bias", "llo_sampler"}
    from src.observation import Observations
    pool = Observations.load(run_dir / "observations", experiment_class=ProbabilityUpdatingExperiment)
    assert len(pool) == 1 and len(pool.latest_round) == 2


def test_full_loop_collects_ground_truth_before_arbitration(tmp_path, monkeypatch):
    import main_probability_updating as mpu

    class _Stop(Exception):
        pass

    class _Arbiter:
        def arbitrate(self, round_obj, *, pool, workspace):
            raise _Stop

    monkeypatch.setattr(mpu, "make_client", lambda cfg: _SchemaMock())
    monkeypatch.setattr(mpu.Arbiter, "from_config", classmethod(lambda cls, **kw: _Arbiter()))
    monkeypatch.setattr(mpu.Improver, "from_config", classmethod(lambda cls, **kw: None))
    monkeypatch.setattr(mpu.TheoryGenerator, "from_config", classmethod(lambda cls, **kw: None))
    old = (ProbabilityUpdatingExperiment.REPORT_ROUND10, ProbabilityUpdatingExperiment.REPORT_ROUND5)
    try:
        with pytest.raises(_Stop):
            mpu.main(["--n_runs", "10", "--out_path", str(tmp_path), "--llm_model", "mock",
                      *([] if FITS.exists() else ["--no_calibration"])])
    finally:
        ProbabilityUpdatingExperiment.set_reporting(*old)
    from src.observation import Observations
    run_dir = next(tmp_path.iterdir())
    assert run_dir.name.startswith("gt_weak_strong_evidence_llo_bias_vs_llo_sampler")
    pool = Observations.load(run_dir / "observations", experiment_class=ProbabilityUpdatingExperiment)
    for obs in pool.latest_round.observations:
        assert obs.real_value is not None
        assert {p.label for p in obs.predicted_values} == {"pi_1", "pi_2"}
    assert "ground truth" in (run_dir / "designs.md").read_text()


def test_item_information_refit_rival_mimics_nested_generator():
    import main_probability_item_info as mii
    th = {n: _load(n) for n in ("llo_bias", "weak_strong_evidence", "llo_sampler")}
    params = {("llo_bias", "s"): {"alpha": 0.8, "beta": 0.5, "sigma": 0.6, "epsilon": 0.1, "round10": 0.1, "round5": 0.1},
              ("weak_strong_evidence", "s"): {"alpha": 0.7, "beta": 0.6, "gamma": 0.6, "sigma": 0.5,
                                              "epsilon": 0.1, "round10": 0.1, "round5": 0.1},
              ("llo_sampler", "s"): {"alpha": 0.8, "beta": 0.5, "N": 15.0, "tau": 0.02, "epsilon": 0.1,
                                     "round10": 0.1, "round5": 0.1}}
    items = mii.item_pool([0.2, 0.5, 0.9], [0.6, 0.9, 0.99])
    stim = mii.stimulus(items["prior"], items["log_lr"])
    report = mii.ReportModel(step=1, rounding=True)
    pred = mii.predictions(th, ["s"], params, stim, report)
    pairs, info = mii.refit_information(th, ["s"], params, pred, stim, np.ones(len(items)), 1, workers=2)
    per_trial = {p: info[i, 0].mean() for i, p in enumerate(pairs)}
    assert (info >= 0).all()
    # llo_bias is weak_strong_evidence with gamma = 1: the refit rival mimics it almost exactly
    assert per_trial[("llo_bias", "weak_strong_evidence")] < 0.002
    # the reverse, and sampling vs log-odds noise, are separable
    assert per_trial[("weak_strong_evidence", "llo_bias")] > 0.005
    assert per_trial[("llo_sampler", "llo_bias")] > 0.005


def test_greedy_test_respects_repeat_cap():
    import main_probability_item_info as mii
    info = np.array([[1.0, 0.1, 0.0], [0.0, 0.1, 1.0]])
    counts = mii.greedy_test(info, n_trials=8, max_repeats=3)
    assert counts.sum() == 8 and counts.max() <= 3
    assert counts[0] == 3 and counts[2] == 3          # each pair's best item used up to the cap
    with pytest.raises(ValueError):
        mii.greedy_test(info, n_trials=10, max_repeats=3)


def test_greedy_worst_case_serves_the_weak_study():
    import main_probability_item_info as mii
    # One pair, two studies. Item 0 is very informative in study A only; item 1 is moderately
    # informative in study B only. The mean objective piles onto item 0; the worst-case one
    # must also buy item 1, and ignores a study cell that is masked out.
    info = np.array([[[1.0, 0.0], [0.0, 0.2]]])            # (pairs, studies, items)
    mean_counts = mii.greedy_test(info, n_trials=4, max_repeats=4, objective="mean")
    worst_counts = mii.greedy_test(info, n_trials=4, max_repeats=4, objective="worst")
    assert mean_counts[0] == 4
    assert worst_counts[1] >= 2
    masked = mii.greedy_test(info, n_trials=4, max_repeats=4, objective="worst",
                             cells=np.array([[True, False]]))
    assert masked[0] == 4


def test_estimation_block_spreads_evidence_strengths():
    import main_probability_item_info as mii
    th = {"weak_strong_evidence": _load("weak_strong_evidence")}
    params = {("weak_strong_evidence", s): {"alpha": 0.8, "beta": b, "gamma": g, "sigma": 0.6, "epsilon": 0.1,
                                            "round10": 0.1, "round5": 0.1}
              for s, b, g in (("s1", 0.6, 0.6), ("s2", 0.8, 0.8))}
    items = mii.item_pool([0.2, 0.5, 0.8], [0.55, 0.7, 0.9, 0.99])
    stim = mii.stimulus(items["prior"], items["log_lr"])
    report = mii.ReportModel(step=1, rounding=True)
    counts = mii.estimation_block(th, ["s1", "s2"], params, stim, report, ["weak_strong_evidence"],
                                  n_trials=16, max_repeats=4)
    assert counts.sum() == 16 and counts.max() <= 4
    strengths = set(np.round(np.abs(items["log_lr"][counts > 0]), 2)) - {0.0}
    assert len(strengths) >= 2                       # curvature in |log LR| needs more than one strength
    se = mii.fisher_se(th["weak_strong_evidence"], params[("weak_strong_evidence", "s1")], stim, counts, report)
    assert np.isfinite(se["gamma"]) and se["gamma"] < 1.0


def test_model_similarity_classifies_pairs():
    import main_probability_model_similarity as ms
    rows = []
    # "small" is mimicked by "big" everywhere, not the reverse; "x" and "y" mimic each other.
    for g, r, v in [("small", "big", 0.0), ("big", "small", 0.3), ("x", "y", 0.001), ("y", "x", 0.0005),
                    ("small", "x", 0.01), ("x", "small", 0.5), ("big", "x", 0.4), ("x", "big", 0.4),
                    ("small", "y", 0.4), ("y", "small", 0.4), ("big", "y", 0.4), ("y", "big", 0.4)]:
        rows += [{"generator": g, "rival": r, "regime": "fit", "best_item_info": v, "mean_info": v / 2}] * 3
    pairs = ms.classify_pairs(pd.DataFrame(rows), tol=0.002, near=0.02, share=0.8).set_index(["theory_a", "theory_b"])
    assert pairs.loc[("big", "small"), "relation"] == "nested"
    assert tuple(pairs.loc[("big", "small"), ["special_case", "of"]]) == ("small", "big")
    assert pairs.loc[("x", "y"), "relation"] == "equivalent"
    assert pairs.loc[("small", "x"), "relation"] == "near"
    assert pairs.loc[("big", "x"), "relation"] == "distinct"


def test_model_similarity_flexibility_and_identifiability():
    import main_probability_item_info as mii
    import main_probability_model_similarity as ms
    from src.probability_updating.fit import ReportModel
    rng = np.random.default_rng(0)
    items = mii.item_pool([0.2, 0.5, 0.8], [0.6, 0.9])
    stim = mii.stimulus(items["prior"], items["log_lr"])
    report = ReportModel(step=1, rounding=True)
    rounding = {"round10": 0.1, "round5": 0.1}
    small, big = _load("bayes_noise"), _load("llo_bias")
    f_small = ms.flexibility(small, ms.draw_parameters(small, 30, rounding, rng), stim, report)
    f_big = ms.flexibility(big, ms.draw_parameters(big, 30, rounding, rng), stim, report)
    # The mean rule of llo_bias has free weights; bayes_noise's mean is fixed by Bayes' rule. (Mutual
    # information also counts noise and lapse ranges, so it need not follow the parameter count.)
    assert f_big["sd_predicted_mean"] > f_small["sd_predicted_mean"]
    assert 0 < f_small["mutual_info"] < np.log(30)
    ident = ms.identifiability("llo_bias", big, "fit0", ms.draw_parameters(big, 1, rounding, rng)[0], stim, report)
    assert ident["k"] == len(parameter_bounds(big)) and ident["min_eig"] >= 0


def test_rt_adjustment_removes_subject_and_item_effects():
    import main_probability_rt as mrt
    rng = np.random.default_rng(0)
    subj = np.repeat(np.arange(30), 9)
    item = np.tile(np.arange(9), 30)
    # slow subjects and hard items, plus within-person noise
    log_rt = 0.5 * rng.normal(size=30)[subj] + 0.3 * item + 0.2 * rng.normal(size=len(subj))
    df = pd.DataFrame({"subject_id": subj, "_item": item, "trial": np.nan, "rt_sec": np.exp(log_rt)})
    adj = mrt.adjusted_log_rt(df)
    assert np.abs(adj.groupby(df["subject_id"]).mean()).max() < 1e-6
    assert np.abs(adj.groupby(df["_item"]).mean()).max() < 1e-3
    df["adj_rt"] = adj
    thirds = mrt.rt_thirds(df)
    assert set(thirds) == {0, 1, 2} and (thirds.groupby(df["subject_id"]).nunique() == 3).all()


def test_repeat_prior_spike_does_not_depend_on_evidence():
    th = _load("llo_repeat_prior")
    p = {"alpha": 1.0, "beta": 0.7, "sigma": 0.4, "rho": 0.3, "epsilon": 0.0}
    for llr in (0.4, 1.4, 3.0):
        stim = {"prior": 0.2, "log_lr": llr}
        probs = th.predict(p, stim, None)
        without = th.predict({**p, "rho": 0.0}, stim, None)
        assert probs.sum() == pytest.approx(1.0)
        # the shortcut puts rho of the mass on the prior's bin, whatever the evidence
        assert probs[20] - 0.7 * without[20] == pytest.approx(0.3)
    # a prior that isn't a whole percent is split between its neighbours
    probs = th.predict({**p, "beta": 0.0, "alpha": 0.0, "sigma": 0.05}, {"prior": 1 / 3, "log_lr": 2.0}, None)
    assert probs[33] == pytest.approx(0.3 * 2 / 3, abs=1e-3) and probs[34] == pytest.approx(0.1, abs=1e-3)
    # strong evidence: bimodal, one mode at the prior and one near the weighted posterior
    probs = th.predict(p, {"prior": 0.2, "log_lr": 3.0}, None)
    post = 1 / (1 + np.exp(-(np.log(0.2 / 0.8) + 0.7 * 3.0)))
    assert probs[20] > probs[30] and probs[int(round(post * 100))] > probs[40]


def test_strategy_mix_spikes_at_prior_evidence_and_half():
    th = _load("llo_strategy_mix")
    p = {"alpha": 1.0, "beta": 1.0, "sigma": 0.3, "rho_prior": 0.2, "rho_evidence": 0.3, "rho_half": 0.1,
         "epsilon": 0.0}
    stim = {"prior": 0.2, "log_lr": float(np.log(0.9 / 0.1))}   # one 90%-accurate signal
    probs = th.predict(p, stim, None)
    base = th.predict({**p, "rho_prior": 0.0, "rho_evidence": 0.0, "rho_half": 0.0}, stim, None)
    spikes = probs - 0.4 * base
    assert spikes[20] == pytest.approx(0.2, abs=1e-6)     # the prior
    assert spikes[90] == pytest.approx(0.3, abs=1e-6)     # the evidence alone: the signal's accuracy
    assert spikes[50] == pytest.approx(0.1, abs=1e-6)     # fifty-fifty
    # shares above 0.95 in total are scaled down, never below zero integration
    big = th.predict({**p, "rho_prior": 0.9, "rho_evidence": 0.9, "rho_half": 0.9}, stim, None)
    assert big[20] == pytest.approx(0.95 / 3 + 0.05 * base[20], abs=1e-6)


def test_reliability_recovers_known_between_person_spread():
    import main_probability_reliability as mr
    rng = np.random.default_rng(1)
    n_people, tau, se = 2000, 0.3, 0.2
    est = 0.6 + tau * rng.normal(size=n_people) + se * rng.normal(size=n_people)
    r = mr.reliability(est, np.full(n_people, se), n_trials=12)
    assert r["tau"] == pytest.approx(tau, abs=0.03)
    assert r["classical"] == pytest.approx(tau ** 2 / (tau ** 2 + se ** 2), abs=0.08)
    assert r["rel_at_30"] > r["classical"]
    # A minority of poorly identified, wild fits (large SEs) barely moves tau
    se_all = np.where(rng.random(n_people) < 0.1, 1.5, se)
    est = 0.6 + tau * rng.normal(size=n_people) + se_all * rng.normal(size=n_people)
    assert mr.reliability(est, se_all, n_trials=12)["tau"] == pytest.approx(tau, abs=0.04)
    # Huber regression ignores a flipped answer that least squares follows
    X = np.column_stack([np.linspace(-2, 2, 12)])
    y = 0.5 * X[:, 0] + 0.01 * rng.normal(size=12)
    y[3] = -y[3] + 4.0
    b, _ = mr.huber_fit(X, y)
    assert abs(b[0] - 0.5) < 0.05


def test_item_discrimination_partial_rank_correlation_and_leave_one_out():
    import main_probability_item_discrimination as mid
    rng = np.random.default_rng(2)
    # A shared control drives both a and b: the partial correlation is about 0, the plain one is not
    z = rng.normal(size=2000)
    a, b = z + 0.5 * rng.normal(size=2000), z + 0.5 * rng.normal(size=2000)
    assert mid.spearman(a, b) > 0.6
    assert abs(mid.spearman(a, b, z)) < 0.1
    # Leave-one-out β recovers each person's weight, and a strong-evidence item discriminates more
    rows = []
    for s in range(150):
        beta = rng.uniform(0.2, 1.4)
        for llr in (0.4, -0.4, 2.0, -2.0, 1.0, -1.0, 0.4, -2.0):
            y = beta * llr + 0.3 * rng.normal()
            rows.append({"subject_id": s, "prior": 0.5, "log_lr": llr, "response": 1 / (1 + np.exp(-y)),
                         "bayes": 1 / (1 + np.exp(-llr)), "item_id": None, "round": 0, "true_beta": beta})
    d = pd.DataFrame(rows)
    loo = mid.leave_one_out(d, use_alpha=False)
    assert np.corrcoef(loo["beta_rest"], d["true_beta"])[0, 1] > 0.9
    it = mid.empirical_items(d, use_alpha=False, min_people=30)
    it = it.set_index(it["abs_llr"].round(2))
    assert it.loc[2.0, "discrimination"].max() > it.loc[0.4, "discrimination"].max()


def test_item_discrimination_keys_person_specific_evidence_by_event():
    import main_probability_item_discrimination as mid
    rng = np.random.default_rng(3)
    rows = []
    for s in range(60):
        beta = rng.uniform(0.2, 1.4)
        for e in range(4):
            llr = rng.normal(0, 1.5)  # evidence built from each person's own report: no two people share it
            y = beta * llr + 0.3 * rng.normal()
            for ds in ("powell2022", "other"):
                rows.append({"dataset": ds, "subject_id": f"{ds}{s}", "prior": 0.5, "log_lr": llr,
                             "response": 1 / (1 + np.exp(-y)), "bayes": 1 / (1 + np.exp(-llr)),
                             "item_id": f"event{e}", "round": 0})
    d = pd.DataFrame(rows)
    powell = mid.empirical_items(d[d["dataset"] == "powell2022"], use_alpha=False, min_people=30)
    other = mid.empirical_items(d[d["dataset"] == "other"], use_alpha=False, min_people=30)
    assert sorted(powell["item"]) == [f"event{e}|r0" for e in range(4)]
    assert other.empty  # elsewhere an item is also its log LR, which these people never share


def test_beta_test_greedy_maximin_and_calibration():
    import main_probability_beta_test as bt
    # Two studies, two items: item 0 informs study A only, item 1 study B only (β information only)
    info = np.zeros((2, 1, 2, 2, 2))
    info[0, 0, 0] = np.diag([1e-9, 50.0])
    info[1, 0, 1] = np.diag([1e-9, 50.0])
    pops = [{"tau_alpha": 0.3, "tau_beta": 0.3}, {"tau_alpha": 0.3, "tau_beta": 0.3}]
    worst = bt.greedy(info, pops, n_trials=4, max_repeats=4, objective="worst")
    assert list(worst) == [2, 2]                        # the worst study is never left behind
    rel = bt.reliability_of(info, worst, pops)
    assert rel[0] == pytest.approx(rel[1]) and 0 < rel[0] < 1
    # Calibration with k = 1 changes nothing; k > 1 lowers reliability
    assert bt.calibrated(0.8, 1.0) == pytest.approx(0.8)
    assert bt.calibrated(0.8, 3.0) == pytest.approx(1 / (1 + 3 * 0.25))


def test_cross_domain_recovers_shared_and_independent_weights():
    import main_probability_cross_domain as mcd
    rng = np.random.default_rng(3)

    def simulate(shared: bool) -> pd.DataFrame:
        rows = []
        for s in range(300):
            b1 = rng.uniform(0.2, 1.4)
            b2 = b1 if shared else rng.uniform(0.2, 1.4)
            t = 0
            for ctx, b in (("A", b1), ("B", b2)):
                for llr in (1.1, -1.1, 2.2, -2.2, 1.1, -2.2, 2.2, -1.1):
                    y = b * llr + 0.3 * rng.normal()
                    rows.append({"subject_id": f"x:y:{s}", "prior": 0.5, "log_lr": llr, "trial": t, "round": 0,
                                 "response": 1 / (1 + np.exp(-y)), "ctx": ctx})
                    t += 1
        return pd.DataFrame(rows)

    fn = lambda d: (d["ctx"], np.where(d["ctx"] == "A", "kind1", "kind2"))
    _, same, _ = mcd.analyse("sim", simulate(True), fn, min_people=30)
    _, indep, _ = mcd.analyse("sim", simulate(False), fn, min_people=30)
    assert same[0]["disattenuated"] > 0.85
    assert abs(indep[0]["disattenuated"]) < 0.2


def test_pilot_items_are_balanced():
    import importlib.util
    spec = importlib.util.spec_from_file_location("dpi", "scripts/design_pilot_items.py")
    dpi = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dpi)
    items = dpi.parameters()
    items["domain"] = dpi.assign_domains(items)
    score = items[items["role"] == "score"]
    assert len(score) == 30 and not (score["prior"] == 0.5).any()
    assert (score["direction"] > 0).sum() == 15
    assert score.groupby("domain").size().eq(5).all() and score["domain"].nunique() == 6
    # each domain gets every evidence strength
    assert score.groupby("domain")["accuracy"].nunique().eq(3).all()
    # Bayes answers are right: prior 20%, a 97% signal for H -> 0.2*0.97 / (0.2*0.97 + 0.8*0.03)
    r = score[(score["prior"] == 0.2) & (score["accuracy"] == 0.97) & (score["direction"] > 0)].iloc[0]
    assert r["bayes"] == pytest.approx(0.2 * 0.97 / (0.2 * 0.97 + 0.8 * 0.03))
