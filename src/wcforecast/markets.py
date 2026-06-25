"""Market odds — **benchmark only**.

This module fetches prediction-market (Polymarket) and traditional-bookmaker
(The Odds API) prices. Per the design's independence principle, market data is used
ONLY to score/benchmark the forecast and is NEVER an input to the model.
"""
from __future__ import annotations

import csv
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

from .data import CACHE
from .teams import INDEX

# --------------------------------------------------------------------------- #
# Polymarket (prediction market, no API key)                                  #
# --------------------------------------------------------------------------- #
GAMMA_API = "https://gamma-api.polymarket.com"
CLOB_API = "https://clob.polymarket.com"
WORLD_CUP_TAG_ID = 102232
GAME_SLUG_RE = re.compile(r"^fifwc-.+-\d{4}-\d{2}-\d{2}$")
_PM_NAMES = {"Korea Republic": "South Korea", "Czechia": "Czech Republic",
             "Bosnia-Herzegovina": "Bosnia and Herzegovina", "USA": "United States",
             "Türkiye": "Turkey", "Cabo Verde": "Cape Verde", "Curacao": "Curaçao",
             "Côte d'Ivoire": "Ivory Coast", "Congo DR": "DR Congo"}


def _pm_name(n):
    return _PM_NAMES.get((n or "").strip(), (n or "").strip())


def devig(p_home, p_draw, p_away):
    """Normalise three implied probabilities to sum 1 (linear de-vig); None if absurd."""
    s = p_home + p_draw + p_away
    return None if not (0.5 < s < 2.0) else (p_home / s, p_draw / s, p_away / s)


def _pm_split_title(title):
    parts = re.split(r"\s+vs\.?\s+", title or "", maxsplit=1)
    return (_pm_name(parts[0]), _pm_name(parts[1])) if len(parts) == 2 else (None, None)


def polymarket_finished_games(end_date_min="2026-06-01", end_date_max=None, closed="true"):
    """List finished (or started-but-decided) World Cup match events."""
    if end_date_max is None:
        end_date_max = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    games, offset = [], 0
    while True:
        r = requests.get(f"{GAMMA_API}/events", params={
            "tag_id": WORLD_CUP_TAG_ID, "closed": closed,
            "end_date_min": end_date_min, "end_date_max": end_date_max,
            "limit": 100, "offset": offset}, timeout=15)
        r.raise_for_status()
        batch = r.json()
        games += [{"slug": e["slug"], "title": e["title"], "kickoff": e["endDate"]}
                  for e in batch if GAME_SLUG_RE.match(e["slug"])]
        if len(batch) < 100:
            break
        offset += 100
    return sorted(games, key=lambda g: g["kickoff"])


def polymarket_outcome(slug):
    """Realised result of a settled event: dict(outcome=home/draw/away, winner, ...) or None."""
    e = requests.get(f"{GAMMA_API}/events", params={"slug": slug}, timeout=15).json()
    if not e:
        return None
    event = e[0]
    ml = [m for m in event["markets"] if m.get("sportsMarketType") == "moneyline"]
    home, away = _pm_split_title(event.get("title", ""))
    hits = []
    for m in ml:
        outs = json.loads(m["outcomes"])
        prices = [float(p) for p in json.loads(m["outcomePrices"])]
        if prices[outs.index("Yes")] > 0.99:
            hits.append(m["groupItemTitle"])
    if len(hits) != 1:
        return None
    if hits[0].startswith("Draw"):
        return {"outcome": "draw", "winner": None, "home_team": home, "away_team": away}
    winner = _pm_name(hits[0])
    return {"outcome": "home" if winner == home else "away", "winner": winner,
            "home_team": home, "away_team": away}


def _clob_price_before(token_id, kickoff_ts, fidelity=3600):
    try:
        r = requests.get(f"{CLOB_API}/prices-history", params={
            "market": token_id, "interval": "max", "fidelity": fidelity}, timeout=15)
        r.raise_for_status()
        pts = r.json().get("history", [])
    except Exception:
        return None
    elig = [p for p in pts if float(p.get("t", 1e18)) < kickoff_ts]
    return float(max(elig, key=lambda p: float(p["t"]))["p"]) if elig else None


def polymarket_prematch_1x2(slug, fidelity=3600):
    """Pre-kickoff implied 1X2 (de-vigged), relative to the title's home/away. Or None."""
    e = requests.get(f"{GAMMA_API}/events", params={"slug": slug}, timeout=15).json()
    if not e:
        return None
    event = e[0]
    ml = [m for m in event["markets"] if m.get("sportsMarketType") == "moneyline"]
    if len(ml) != 3:
        return None
    home, away = _pm_split_title(event.get("title", ""))
    kts = datetime.fromisoformat(event["endDate"].replace("Z", "+00:00")).timestamp()
    px = {}
    for m in ml:
        outs = json.loads(m["outcomes"])
        tok = json.loads(m["clobTokenIds"])
        p = _clob_price_before(tok[outs.index("Yes")], kts, fidelity)
        name = m["groupItemTitle"]
        px["draw" if name.startswith("Draw") else _pm_name(name)] = p
    if None in (px.get(home), px.get("draw"), px.get(away)):
        return None
    dv = devig(px[home], px["draw"], px[away])
    return None if dv is None else {"home": dv[0], "draw": dv[1], "away": dv[2],
                                    "home_team": home, "away_team": away}


# --------------------------------------------------------------------------- #
# Traditional bookmakers (The Odds API, needs ODDS_API_KEY) — cached          #
# --------------------------------------------------------------------------- #
ODDS_API = "https://api.the-odds-api.com/v4"
_ODDS_CACHE = CACHE / "bookmaker_odds.json"
_ODDS_TTL = 6 * 3600
_BK_NAMES = {"USA": "United States", "Korea Republic": "South Korea", "South Korea": "South Korea",
             "Czechia": "Czech Republic", "Turkiye": "Turkey", "Türkiye": "Turkey",
             "Cape Verde Islands": "Cape Verde", "Cote d'Ivoire": "Ivory Coast",
             "Côte d'Ivoire": "Ivory Coast", "DR Congo": "DR Congo", "Curacao": "Curaçao",
             "IR Iran": "Iran"}
_QUOTA_HEADERS = ("x-requests-remaining", "x-requests-used", "x-requests-last")
PROP_MARKETS = ("alternate_totals", "alternate_totals_corners", "alternate_totals_cards")


def _dotenv_key() -> str | None:
    """Read ``ODDS_API_KEY`` from a local .env if the shell environment is unset."""
    for base in (Path.cwd(), *Path.cwd().parents):
        path = base / ".env"
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            if key.strip() == "ODDS_API_KEY":
                return value.strip().strip("\"'")
    return None


def _odds_key(key=None):
    key = key or os.environ.get("ODDS_API_KEY") or _dotenv_key()
    if not key:
        raise SystemExit("Set ODDS_API_KEY (free at https://the-odds-api.com) to fetch "
                         "bookmaker odds, or skip with --no-bookmaker.")
    return key


def quota_from_headers(headers) -> dict[str, str]:
    """Extract The Odds API usage headers from a response."""
    return {h: headers[h] for h in _QUOTA_HEADERS if h in headers}


def estimate_usage_cost(regions: str, markets: str = "h2h") -> int:
    """Estimate current-odds cost: number of unique regions × unique markets."""
    rs = {r.strip() for r in regions.split(",") if r.strip()}
    ms = {m.strip() for m in markets.split(",") if m.strip()}
    return len(rs) * len(ms)


def quota_status(key=None) -> dict[str, str]:
    """Fetch current usage headers via the zero-cost ``/sports`` endpoint."""
    r = requests.get(f"{ODDS_API}/sports", params={"apiKey": _odds_key(key)}, timeout=20)
    r.raise_for_status()
    return quota_from_headers(r.headers)


def _iso_from_ts(ts: float) -> str:
    return datetime.fromtimestamp(float(ts), timezone.utc).replace(microsecond=0).isoformat()


def fetch_bookmaker_odds(key=None, regions="eu,uk", markets="h2h",
                         use_cache=True, max_age=_ODDS_TTL, return_meta: bool = False):
    """Raw World Cup odds from The Odds API, cached to avoid burning the free quota."""
    sig = f"{regions}|{markets}"
    if use_cache and _ODDS_CACHE.exists():
        try:
            c = json.loads(_ODDS_CACHE.read_text())
            ts = c.get("ts", 0)
            age = time.time() - ts
            if c.get("sig") == sig and age < max_age:
                meta = {"cached": True, "cache_age_seconds": age,
                        "cache_max_age_seconds": max_age,
                        "fetched_at": c.get("fetched_at") or _iso_from_ts(ts),
                        "quota": c.get("quota", {})}
                return (c["data"], meta) if return_meta else c["data"]
        except Exception:
            pass
    r = requests.get(f"{ODDS_API}/sports/soccer_fifa_world_cup/odds", params={
        "apiKey": _odds_key(key), "regions": regions, "markets": markets,
        "oddsFormat": "decimal"}, timeout=20)
    r.raise_for_status()
    data = r.json()
    quota = quota_from_headers(r.headers)
    fetched_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    CACHE.mkdir(parents=True, exist_ok=True)
    _ODDS_CACHE.write_text(json.dumps({"ts": time.time(), "sig": sig,
                                       "fetched_at": fetched_at, "quota": quota,
                                       "data": data}))
    meta = {"cached": False, "cache_age_seconds": 0.0,
            "cache_max_age_seconds": max_age, "fetched_at": fetched_at, "quota": quota}
    return (data, meta) if return_meta else data


def bookmaker_consensus_1x2(event):
    """Average implied 1X2 across all bookmakers in an event, de-vigged. Or None."""
    home, away = event["home_team"], event["away_team"]
    acc = {"home": [], "draw": [], "away": []}
    for bk in event.get("bookmakers", []):
        for mk in bk.get("markets", []):
            if mk.get("key") != "h2h":
                continue
            o = {x["name"]: x["price"] for x in mk["outcomes"]}
            if home in o and away in o and "Draw" in o:
                acc["home"].append(1.0 / o[home])
                acc["draw"].append(1.0 / o["Draw"])
                acc["away"].append(1.0 / o[away])
    if not acc["home"]:
        return None
    ph, pd_, pa = (sum(acc[k]) / len(acc[k]) for k in ("home", "draw", "away"))
    dv = devig(ph, pd_, pa)
    return None if dv is None else {
        "home_team": _BK_NAMES.get(home, home), "away_team": _BK_NAMES.get(away, away),
        "kickoff": event.get("commence_time"), "n_books": len(acc["home"]),
        "overround": ph + pd_ + pa, "p1x2": dv}


def bookmaker_games(key=None, regions="eu,uk", use_cache=True, max_age=_ODDS_TTL,
                    return_meta: bool = False):
    """Per-match bookmaker consensus 1X2 for all upcoming World Cup matches."""
    events, meta = fetch_bookmaker_odds(key, regions=regions, use_cache=use_cache,
                                        max_age=max_age, return_meta=True)
    out = [bookmaker_consensus_1x2(e) for e in events]
    out = [g for g in out if g and g["home_team"] in INDEX and g["away_team"] in INDEX]
    games = sorted(out, key=lambda g: g["kickoff"] or "")
    return (games, meta) if return_meta else games


def _bk_name(n):
    return _BK_NAMES.get((n or "").strip(), (n or "").strip())


def _price(outcomes: dict, raw_name: str, canonical_name: str):
    if raw_name in outcomes:
        return outcomes[raw_name]
    if canonical_name in outcomes:
        return outcomes[canonical_name]
    return None


def bookmaker_snapshot_rows(events, fetched_at: str | None = None) -> list[dict]:
    """Flatten The Odds API events into one CSV-ready row per bookmaker 1X2 market."""
    fetched_at = fetched_at or datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    rows = []
    for event in events:
        raw_home, raw_away = event.get("home_team"), event.get("away_team")
        home, away = _bk_name(raw_home), _bk_name(raw_away)
        if home not in INDEX or away not in INDEX:
            continue
        for bk in event.get("bookmakers", []):
            for mk in bk.get("markets", []):
                if mk.get("key") != "h2h":
                    continue
                outcomes = {x.get("name"): float(x["price"]) for x in mk.get("outcomes", [])
                            if x.get("name") and x.get("price")}
                oh = _price(outcomes, raw_home, home)
                od = outcomes.get("Draw")
                oa = _price(outcomes, raw_away, away)
                if not (oh and od and oa):
                    continue
                ih, id_, ia = 1.0 / oh, 1.0 / od, 1.0 / oa
                fair = devig(ih, id_, ia)
                if fair is None:
                    continue
                fh, fd, fa = fair
                rows.append({
                    "fetched_at": fetched_at,
                    "event_id": event.get("id", ""),
                    "commence_time": event.get("commence_time", ""),
                    "home_team": home,
                    "away_team": away,
                    "bookmaker_key": bk.get("key", ""),
                    "bookmaker_title": bk.get("title", ""),
                    "bookmaker_last_update": bk.get("last_update", ""),
                    "market_last_update": mk.get("last_update", ""),
                    "odds_home": oh,
                    "odds_draw": od,
                    "odds_away": oa,
                    "implied_home": ih,
                    "implied_draw": id_,
                    "implied_away": ia,
                    "overround": ih + id_ + ia,
                    "fair_home": fh,
                    "fair_draw": fd,
                    "fair_away": fa,
                })
    return sorted(rows, key=lambda r: (r["commence_time"], r["home_team"],
                                      r["away_team"], r["bookmaker_key"]))


def _snapshot_key(row: dict) -> tuple[str, str, str, str]:
    return (str(row.get("fetched_at", "")), str(row.get("event_id", "")),
            str(row.get("bookmaker_key", "")), str(row.get("market_last_update", "")))


def append_snapshot_csv(path, rows: list[dict]) -> int:
    """Append odds snapshot rows to ``path`` and write a header for new files."""
    if not rows:
        return 0
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        with path.open(newline="", encoding="utf-8") as f:
            seen = {_snapshot_key(r) for r in csv.DictReader(f)}
        rows = [r for r in rows if _snapshot_key(r) not in seen]
        if not rows:
            return 0
    write_header = not path.exists() or path.stat().st_size == 0
    fieldnames = list(rows[0])
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def collect_bookmaker_snapshots(key=None, regions="eu,uk", out=None,
                                use_cache: bool = True, max_age=_ODDS_TTL,
                                return_meta: bool = False):
    """Fetch current 1X2 odds from The Odds API and append CSV training snapshots."""
    events, meta = fetch_bookmaker_odds(key=key, regions=regions, markets="h2h",
                                        use_cache=use_cache, max_age=max_age,
                                        return_meta=True)
    rows = bookmaker_snapshot_rows(events, fetched_at=meta.get("fetched_at"))
    path = None
    if out is None:
        n = len(rows)
    else:
        path = Path(out)
        n = append_snapshot_csv(path, rows)
    return (n, path, meta) if return_meta else (n, path)


def events_on_china_date(events: list[dict], date_cn: str) -> list[dict]:
    """Filter The Odds API events by kickoff date in Asia/Shanghai."""
    out = []
    tz = ZoneInfo("Asia/Shanghai")
    for event in events:
        kickoff = event.get("commence_time")
        if not kickoff:
            continue
        dt = datetime.fromisoformat(kickoff.replace("Z", "+00:00")).astimezone(tz)
        if dt.date().isoformat() == date_cn:
            out.append(event)
    return sorted(out, key=lambda e: e.get("commence_time", ""))


def fetch_event_odds(event_id: str, market: str, key=None, regions="eu") -> tuple[dict, dict]:
    """Fetch one event-level market from The Odds API."""
    r = requests.get(f"{ODDS_API}/sports/soccer_fifa_world_cup/events/{event_id}/odds",
                     params={"apiKey": _odds_key(key), "regions": regions,
                             "markets": market, "oddsFormat": "decimal"},
                     timeout=90)
    r.raise_for_status()
    return r.json(), quota_from_headers(r.headers)


def collect_prop_markets(date_cn: str, regions="eu", markets=PROP_MARKETS, out=None) -> Path:
    """Collect event-level totals/corners/cards markets for events on a China date."""
    events = fetch_bookmaker_odds(regions=regions, markets="h2h", use_cache=True)
    targets = events_on_china_date(events, date_cn)
    out = Path(out or CACHE.parent / "market" / f"event_props_{date_cn}_cn.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    collected = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}

    for event in targets:
        event_id = event["id"]
        home, away = _bk_name(event.get("home_team")), _bk_name(event.get("away_team"))
        collected.setdefault(event_id, {"home": home, "away": away, "markets": {}})
        for market in markets:
            if market in collected[event_id]["markets"]:
                continue
            data, quota = fetch_event_odds(event_id, market, regions=regions)
            collected[event_id]["markets"][market] = {
                "fetched_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                "quota": quota,
                "data": data,
            }
            out.write_text(json.dumps(collected, ensure_ascii=False, indent=2), encoding="utf-8")
    return out
