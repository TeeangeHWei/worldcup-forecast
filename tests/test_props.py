import numpy as np

from wcforecast import props


def test_total_pmf_from_score_matrix():
    scores = np.array([[0.2, 0.3], [0.1, 0.4]])
    pmf = props.total_pmf(scores)
    assert np.allclose(pmf, [0.2, 0.4, 0.4])


def test_asian_total_ev_handles_integer_push():
    pmf = np.array([0.1, 0.2, 0.4, 0.3])
    out = props.asian_total_ev(pmf, "Under", 2.0, 2.0)
    assert abs(out["model_win"] - 0.3) < 1e-12
    assert abs(out["push"] - 0.4) < 1e-12
    assert abs(out["model_loss"] - 0.3) < 1e-12
    assert abs(out["ev"]) < 1e-12


def test_paired_market_rows_adds_fair_probabilities():
    rows = [
        {"bookmaker_key": "pin", "point": 2.5, "side": "Over", "price": 2.0},
        {"bookmaker_key": "pin", "point": 2.5, "side": "Under", "price": 2.0},
    ]
    paired = props.paired_market_rows(rows)
    assert len(paired) == 2
    assert all(abs(row["fair_prob"] - 0.5) < 1e-12 for row in paired)


def test_side_cn_translates_over_under():
    assert props._side_cn("Over") == "大"
    assert props._side_cn("Under") == "小"
