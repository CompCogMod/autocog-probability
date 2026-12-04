"""Tests for main_probability_test_length.py helpers."""
import pandas as pd
import pytest

pytest.importorskip("matplotlib")
import main_probability_test_length as tl  # noqa: E402


def test_smallest_returns_first_length_meeting_target():
    s = pd.DataFrame({"items": [10, 11, 12], "r": [0.7, 0.8, 0.9]})
    assert tl.smallest(s, "r", 0.8) == "11"
    assert tl.smallest(s, "r", 0.95) == ">40"


def test_observed_projection_equals_split_half_at_own_length(tmp_path, monkeypatch):
    rel = pd.DataFrame({"group": ["a/x"], "param": ["beta"], "trials_per_person": [20.0], "split_half": [0.6]})
    path = tmp_path / "reliability.csv"
    rel.to_csv(path, index=False)
    monkeypatch.setattr(tl, "REL", path)
    obs = tl.observed().set_index("items")["split_half_projected"]
    assert obs[20] == pytest.approx(0.6)
    assert obs[40] == pytest.approx(2 * 0.6 / 1.6)
