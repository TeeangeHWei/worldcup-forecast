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


def test_estimate_usage_cost_counts_unique_regions_and_markets():
    assert markets.estimate_usage_cost("eu", "h2h") == 1
    assert markets.estimate_usage_cost("eu,uk", "h2h") == 2
    assert markets.estimate_usage_cost("eu,uk,eu", "h2h,spreads,totals") == 6


def test_quota_from_headers_extracts_usage_keys():
    headers = {"x-requests-remaining": "498", "x-requests-used": "2",
               "x-requests-last": "1", "content-type": "application/json"}
    assert markets.quota_from_headers(headers) == {
        "x-requests-remaining": "498",
        "x-requests-used": "2",
        "x-requests-last": "1",
    }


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
    assert markets.append_snapshot_csv(path, rows) == 0
    lines = path.read_text().splitlines()
    assert len(lines) == 2
    assert lines[0].startswith("fetched_at,event_id,commence_time")


def test_fetch_bookmaker_odds_uses_fresh_cache(tmp_path, monkeypatch):
    cache = tmp_path / "cache.json"
    monkeypatch.setattr(markets, "_ODDS_CACHE", cache)
    cache.write_text('{"ts": 1782360000, "sig": "eu|h2h", "quota": '
                     '{"x-requests-remaining": "499"}, "data": [{"id": "evt_1"}]}')
    monkeypatch.setattr(markets.time, "time", lambda: 1782360100)

    def fail_get(*args, **kwargs):
        raise AssertionError("cache hit should not call the API")

    monkeypatch.setattr(markets.requests, "get", fail_get)
    data, meta = markets.fetch_bookmaker_odds(regions="eu", max_age=3600, return_meta=True)
    assert data == [{"id": "evt_1"}]
    assert meta["cached"] is True
    assert meta["fetched_at"] == "2026-06-25T04:00:00+00:00"
    assert meta["quota"]["x-requests-remaining"] == "499"


def test_events_on_china_date_filters_by_shanghai_date():
    events = [
        {"id": "a", "commence_time": "2026-06-25T20:00:00Z"},
        {"id": "b", "commence_time": "2026-06-26T20:00:00Z"},
    ]
    assert [e["id"] for e in markets.events_on_china_date(events, "2026-06-26")] == ["a"]
