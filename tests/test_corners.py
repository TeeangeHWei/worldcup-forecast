import pandas as pd

from wcforecast import corners


def _training():
    return pd.DataFrame([
        {"home_team": "France", "away_team": "Germany", "home_corners": 6, "away_corners": 4},
        {"home_team": "France", "away_team": "Spain", "home_corners": 5, "away_corners": 5},
        {"home_team": "Germany", "away_team": "Spain", "home_corners": 3, "away_corners": 7},
    ])


def test_fit_corner_model_expected_total_is_positive():
    model = corners.fit_corner_model(_training())
    h, a = model.expected("France", "Germany")
    assert h > 0
    assert a > 0
    assert abs((h + a) - (2 * model.mean_for)) < 1e-9


def test_pressure_share_adjusts_corner_split_but_not_total():
    model = corners.fit_corner_model(_training())
    h0, a0 = model.expected("France", "Germany")
    h1, a1 = model.expected("France", "Germany", pressure_share=0.2, pressure_weight=1.0)
    assert abs((h0 + a0) - (h1 + a1)) < 1e-9
    assert h1 < h0
    assert abs(h1 / (h1 + a1) - 0.2) < 1e-9


def test_corner_total_ev_has_valid_probabilities():
    model = corners.fit_corner_model(_training())
    out = corners.total_ev(model, "France", "Germany", "Over", 9.0, 0.9)
    assert 0 <= out["model_win"] <= 1
    assert 0 <= out["model_loss"] <= 1
    assert 0 <= out["push"] <= 1
    assert abs(out["model_win"] + out["model_loss"] + out["push"] - 1) < 1e-6


def test_corner_handicap_ev_has_valid_probabilities():
    model = corners.fit_corner_model(_training())
    out = corners.handicap_ev(model, "France", "Germany", "France", -1.5, 1.0)
    assert 0 <= out["model_win"] <= 1
    assert 0 <= out["model_loss"] <= 1
    assert 0 <= out["push"] <= 1
