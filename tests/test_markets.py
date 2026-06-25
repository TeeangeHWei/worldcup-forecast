from wcforecast import markets


def _sample_event():
    return {
        "id": "evt_1",
        "commence_time": "2026-06-26T19:00:00Z",
        "home_team": "Norway",
        "away_team": "France",
        "bookmakers": [{
            "key": "pinnacle",
            "title": "Pinnacle",
            "last_update": "2026-06-25T12:00:00Z",
            "markets": [{
                "key": "h2h",
                "last_update": "2026-06-25T12:01:00Z",
                "outcomes": [
                    {"name": "Norway", "price": 6.0},
                    {"name": "Draw", "price": 4.0},
                    {"name": "France", "price": 1.6},
                ],
            }],
        }],
    }


def test_devig_normalises_implied_probabilities():
    h, d, a = markets.devig(0.2, 0.3, 0.6)
    assert abs(h + d + a - 1.0) < 1e-12
    assert a > d > h


def test_bookmaker_snapshot_rows_flattens_1x2_market():
    rows = markets.bookmaker_snapshot_rows([_sample_event()], fetched_at="2026-06-25T12:02:00Z")
    assert len(rows) == 1
    row = rows[0]
    assert row["home_team"] == "Norway"
    assert row["away_team"] == "France"
    assert row["bookmaker_key"] == "pinnacle"
    assert row["odds_home"] == 6.0
    assert row["odds_draw"] == 4.0
    assert row["odds_away"] == 1.6
    assert row["overround"] > 1.0
    assert abs(row["fair_home"] + row["fair_draw"] + row["fair_away"] - 1.0) < 1e-12


def test_append_snapshot_csv_writes_header_once(tmp_path):
    rows = markets.bookmaker_snapshot_rows([_sample_event()], fetched_at="2026-06-25T12:02:00Z")
    path = tmp_path / "odds.csv"
    assert markets.append_snapshot_csv(path, rows) == 1
    assert markets.append_snapshot_csv(path, rows) == 1
    lines = path.read_text().splitlines()
    assert len(lines) == 3
    assert lines[0].startswith("fetched_at,event_id,commence_time")
