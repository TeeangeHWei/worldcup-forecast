"""Independent corner-kick model from StatsBomb open event data.

This intentionally does not train on bookmaker lines. It learns team corner-for and
corner-against rates from open international-tournament event data, with shrinkage for
teams with few or no observations.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.stats import nbinom, poisson

from .data import CACHE
from .teams import CONFEDERATION

STATSBOMB_BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
CORNER_CACHE = CACHE / "statsbomb_corners.csv"
STATSBOMB_CACHE = CACHE / "statsbomb"

# Recent international competitions available in StatsBomb open data.
STATSBOMB_COMPETITIONS = (
    (43, 106, "FIFA World Cup 2022"),
    (43, 3, "FIFA World Cup 2018"),
    (55, 282, "UEFA Euro 2024"),
    (55, 43, "UEFA Euro 2020"),
    (223, 282, "Copa America 2024"),
)

_SB_NAMES = {
    "Côte d'Ivoire": "Ivory Coast",
    "Czechia": "Czech Republic",
    "IR Iran": "Iran",
    "Korea Republic": "South Korea",
    "South Korea": "South Korea",
    "United States of America": "United States",
    "USA": "United States",
}


def _name(name: str) -> str:
    return _SB_NAMES.get(name, name)


def _json(url: str, cache_path: Path):
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    last_error = None
    for _ in range(4):
        try:
            r = requests.get(url, timeout=90)
            r.raise_for_status()
            cache_path.write_text(r.text, encoding="utf-8")
            return r.json()
        except requests.RequestException as exc:
            last_error = exc
    raise last_error


def _corner_counts(match_id: int) -> dict[str, int]:
    events = _json(f"{STATSBOMB_BASE}/events/{match_id}.json",
                   STATSBOMB_CACHE / "events" / f"{match_id}.json")
    counts: dict[str, int] = {}
    for event in events:
        if event.get("type", {}).get("name") != "Pass":
            continue
        if event.get("pass", {}).get("type", {}).get("name") != "Corner":
            continue
        team = _name(event["team"]["name"])
        counts[team] = counts.get(team, 0) + 1
    return counts


def load_corner_training(refresh: bool = False,
                         competitions=STATSBOMB_COMPETITIONS) -> pd.DataFrame:
    """Load or build match-level corner counts from StatsBomb open data."""
    if CORNER_CACHE.exists() and not refresh:
        return pd.read_csv(CORNER_CACHE)

    if CORNER_CACHE.exists() and refresh:
        CORNER_CACHE.unlink()
    rows = []
    for comp_id, season_id, label in competitions:
        matches = _json(f"{STATSBOMB_BASE}/matches/{comp_id}/{season_id}.json",
                        STATSBOMB_CACHE / "matches" / f"{comp_id}_{season_id}.json")
        for match in matches:
            home = _name(match["home_team"]["home_team_name"])
            away = _name(match["away_team"]["away_team_name"])
            corners = _corner_counts(match["match_id"])
            rows.append({
                "match_id": match["match_id"],
                "date": match.get("match_date"),
                "competition": label,
                "home_team": home,
                "away_team": away,
                "home_corners": int(corners.get(home, 0)),
                "away_corners": int(corners.get(away, 0)),
            })
            pd.DataFrame(rows).to_csv(CORNER_CACHE, index=False)
    df = pd.DataFrame(rows)
    CORNER_CACHE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CORNER_CACHE, index=False)
    return df


@dataclass
class CornerModel:
    """Shrunk corner-rate model.

    ``attack`` is a team's corners-for rate, ``defense`` is corners-against allowed.
    Both are shrunken toward confederation and global means to keep sparse international
    samples from overreacting.
    """

    mean_for: float
    total_mean: float
    total_var: float
    attack: dict[str, float]
    defense: dict[str, float]
    conf_attack: dict[str, float]
    conf_defense: dict[str, float]
    global_attack_alpha: float = 6.0

    def _rate(self, team: str, kind: str) -> float:
        table = self.attack if kind == "attack" else self.defense
        if team in table:
            return table[team]
        conf = CONFEDERATION.get(team)
        conf_table = self.conf_attack if kind == "attack" else self.conf_defense
        return conf_table.get(conf, self.mean_for)

    def expected(self, home: str, away: str, pressure_share: float | None = None,
                 pressure_weight: float = 0.8) -> tuple[float, float]:
        """Expected corners for ``home`` and ``away``."""
        h = math.sqrt(self._rate(home, "attack") * self._rate(away, "defense"))
        a = math.sqrt(self._rate(away, "attack") * self._rate(home, "defense"))
        scale = (2 * self.mean_for) / max(h + a, 1e-9)
        h, a = h * scale, a * scale
        if pressure_share is not None:
            total = h + a
            base_share = h / max(total, 1e-9)
            share = ((1.0 - pressure_weight) * base_share
                     + pressure_weight * float(pressure_share))
            share = min(max(share, 0.05), 0.95)
            h, a = total * share, total * (1.0 - share)
        return h, a

    def total_probs(self, home: str, away: str, max_corners: int = 30,
                    pressure_share: float | None = None,
                    pressure_weight: float = 0.8) -> np.ndarray:
        """Total-corner distribution; negative-binomial when historical data is overdispersed."""
        lam_h, lam_a = self.expected(home, away, pressure_share, pressure_weight)
        mu = lam_h + lam_a
        k = np.arange(max_corners + 1)
        if self.total_var <= self.total_mean:
            p = poisson.pmf(k, mu)
        else:
            size = mu ** 2 / max(self.total_var - self.total_mean, 1e-9)
            prob = size / (size + mu)
            p = nbinom.pmf(k, size, prob)
        return p / p.sum()

    def handicap_probs(self, home: str, away: str, side: str, handicap: float,
                       max_corners: int = 24, pressure_share: float | None = None,
                       pressure_weight: float = 0.8) -> dict:
        """Corner handicap win/loss/push probabilities using independent Poisson team rates."""
        lam_h, lam_a = self.expected(home, away, pressure_share, pressure_weight)
        k = np.arange(max_corners + 1)
        ph = poisson.pmf(k, lam_h)
        pa = poisson.pmf(k, lam_a)
        ph = ph / ph.sum()
        pa = pa / pa.sum()
        legs = _split_line(handicap)
        win = loss = push = 0.0
        for leg in legs:
            win_prob = loss_prob = push_prob = 0.0
            for i, pi in enumerate(ph):
                for j, pj in enumerate(pa):
                    margin = i - j + leg if side == home else j - i + leg
                    prob = pi * pj
                    if margin > 0:
                        win_prob += prob
                    elif margin < 0:
                        loss_prob += prob
                    else:
                        push_prob += prob
            weight = 1.0 / len(legs)
            win += weight * win_prob
            loss += weight * loss_prob
            push += weight * push_prob
        return {"model_win": win, "model_loss": loss, "push": push}


def fit_corner_model(df: pd.DataFrame | None = None, alpha: float = 6.0) -> CornerModel:
    """Fit the shrunk corner model from match-level training data."""
    df = load_corner_training() if df is None else df.copy()
    long = pd.concat([
        pd.DataFrame({"team": df["home_team"], "opp": df["away_team"],
                      "for": df["home_corners"], "against": df["away_corners"]}),
        pd.DataFrame({"team": df["away_team"], "opp": df["home_team"],
                      "for": df["away_corners"], "against": df["home_corners"]}),
    ], ignore_index=True)
    mean_for = float(long["for"].mean())
    totals = df["home_corners"] + df["away_corners"]
    total_mean = float(totals.mean())
    total_var = float(totals.var(ddof=1))

    by_team = long.groupby("team").agg(games=("for", "size"),
                                       cf=("for", "sum"),
                                       ca=("against", "sum"))
    attack = {t: float((r.cf + alpha * mean_for) / (r.games + alpha))
              for t, r in by_team.iterrows()}
    defense = {t: float((r.ca + alpha * mean_for) / (r.games + alpha))
               for t, r in by_team.iterrows()}

    conf_rows = []
    for team, row in by_team.iterrows():
        conf = CONFEDERATION.get(team)
        if conf:
            conf_rows.append({"conf": conf, "games": row.games, "cf": row.cf, "ca": row.ca})
    conf_df = pd.DataFrame(conf_rows)
    conf_attack: dict[str, float] = {}
    conf_defense: dict[str, float] = {}
    if not conf_df.empty:
        c = conf_df.groupby("conf").sum(numeric_only=True)
        for conf, row in c.iterrows():
            conf_attack[conf] = float((row.cf + alpha * mean_for) / (row.games + alpha))
            conf_defense[conf] = float((row.ca + alpha * mean_for) / (row.games + alpha))
    return CornerModel(mean_for, total_mean, total_var, attack, defense, conf_attack, conf_defense,
                       global_attack_alpha=alpha)


def _split_line(line: float) -> list[float]:
    frac = round((line - math.floor(line)) * 100) / 100
    if abs(frac - 0.25) < 1e-9:
        return [math.floor(line), math.floor(line) + 0.5]
    if abs(frac - 0.75) < 1e-9:
        return [math.floor(line) + 0.5, math.floor(line) + 1.0]
    return [line]


def total_ev(model: CornerModel, home: str, away: str, side: str, line: float,
             water: float, pressure_share: float | None = None,
             pressure_weight: float = 0.8) -> dict:
    pmf = model.total_probs(home, away, pressure_share=pressure_share,
                            pressure_weight=pressure_weight)
    totals = np.arange(len(pmf))
    legs = _split_line(line)
    win = loss = push = ev = 0.0
    for leg in legs:
        if side == "Over":
            win_prob = float(pmf[totals > leg].sum())
            loss_prob = float(pmf[totals < leg].sum())
        else:
            win_prob = float(pmf[totals < leg].sum())
            loss_prob = float(pmf[totals > leg].sum())
        push_prob = float(pmf[np.isclose(totals, leg)].sum())
        weight = 1.0 / len(legs)
        win += weight * win_prob
        loss += weight * loss_prob
        push += weight * push_prob
        ev += weight * (win_prob * water - loss_prob)
    return {"model_win": win, "model_loss": loss, "push": push, "ev": ev}


def handicap_ev(model: CornerModel, home: str, away: str, side: str, handicap: float,
                water: float, pressure_share: float | None = None,
                pressure_weight: float = 0.8) -> dict:
    probs = model.handicap_probs(home, away, side, handicap, pressure_share=pressure_share,
                                 pressure_weight=pressure_weight)
    probs["ev"] = probs["model_win"] * water - probs["model_loss"]
    return probs


def model_summary(model: CornerModel) -> dict:
    return {
        "mean_for": model.mean_for,
        "total_mean": model.total_mean,
        "total_var": model.total_var,
        "n_teams": len(model.attack),
    }


def save_model_summary(path, model: CornerModel) -> None:
    Path(path).write_text(json.dumps(model_summary(model), indent=2), encoding="utf-8")
