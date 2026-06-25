"""Prop-market helpers: totals, corners/cards market rows, and score-grid reports."""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import poisson

from .teams import HOSTS, INDEX


def score_matrix(model, home: str, away: str, max_goals: int = 12):
    """Posterior mean score matrix plus expected goals for ``home`` and ``away``."""
    atk, deff, mu, hadv, rho = model._posterior()
    h, a = INDEX[home], INDEX[away]
    home_host = 1.0 if home in HOSTS else 0.0
    away_host = 1.0 if away in HOSTS else 0.0
    lam_h = np.exp(mu + atk[:, h] - deff[:, a] + hadv * home_host)
    lam_a = np.exp(mu + atk[:, a] - deff[:, h] + hadv * away_host)

    k = np.arange(max_goals + 1)
    pmf_h = poisson.pmf(k[None, :], lam_h[:, None])
    pmf_a = poisson.pmf(k[None, :], lam_a[:, None])
    joint = pmf_h[:, :, None] * pmf_a[:, None, :]

    rho = np.asarray(rho, dtype=float)
    if np.any(rho != 0.0):
        joint[:, 0, 0] *= np.maximum(1 - lam_h * lam_a * rho, 1e-9)
        joint[:, 0, 1] *= np.maximum(1 + lam_h * rho, 1e-9)
        joint[:, 1, 0] *= np.maximum(1 + lam_a * rho, 1e-9)
        joint[:, 1, 1] *= np.maximum(1 - rho, 1e-9)
    joint = joint / joint.sum(axis=(1, 2), keepdims=True)
    return joint.mean(axis=0), float(lam_h.mean()), float(lam_a.mean())


def total_pmf(score_probs: np.ndarray) -> np.ndarray:
    """Distribution of total goals from a score probability matrix."""
    n = score_probs.shape[0]
    out = np.zeros(2 * n - 1)
    for i in range(n):
        for j in range(n):
            out[i + j] += score_probs[i, j]
    return out


def _leg_probs(pmf: np.ndarray, side: str, line: float) -> tuple[float, float, float]:
    totals = np.arange(len(pmf))
    if side == "Over":
        win = float(pmf[totals > line].sum())
        loss = float(pmf[totals < line].sum())
    else:
        win = float(pmf[totals < line].sum())
        loss = float(pmf[totals > line].sum())
    push = float(pmf[np.isclose(totals, line)].sum())
    return win, loss, push


def asian_total_ev(pmf: np.ndarray, side: str, line: float, decimal_price: float) -> dict:
    """Expected unit-stake return for a goal total, including integer/quarter pushes."""
    frac = round((line - math.floor(line)) * 100) / 100
    if abs(frac - 0.25) < 1e-9:
        legs = [math.floor(line), math.floor(line) + 0.5]
    elif abs(frac - 0.75) < 1e-9:
        legs = [math.floor(line) + 0.5, math.floor(line) + 1.0]
    else:
        legs = [line]

    ev = win = loss = push = 0.0
    for leg in legs:
        p_win, p_loss, p_push = _leg_probs(pmf, side, leg)
        weight = 1.0 / len(legs)
        ev += weight * (p_win * (decimal_price - 1.0) - p_loss)
        win += weight * p_win
        loss += weight * p_loss
        push += weight * p_push
    return {"model_win": win, "model_loss": loss, "push": push, "ev": ev}


def flatten_market(payload: dict, market_key: str) -> list[dict]:
    """Flatten one The Odds API event payload into outcome rows."""
    rows = []
    data = payload["data"]
    for bk in data.get("bookmakers", []):
        for market in bk.get("markets", []):
            if market.get("key") != market_key:
                continue
            for outcome in market.get("outcomes", []):
                if "point" not in outcome or "price" not in outcome:
                    continue
                rows.append({
                    "bookmaker": bk.get("title") or bk.get("key", ""),
                    "bookmaker_key": bk.get("key", ""),
                    "market": market_key,
                    "side": outcome.get("name"),
                    "point": float(outcome["point"]),
                    "price": float(outcome["price"]),
                    "water": float(outcome["price"]) - 1.0,
                })
    return rows


def paired_market_rows(rows: list[dict]) -> list[dict]:
    """Add per-bookmaker de-vigged probabilities for Over/Under rows on the same line."""
    by_line: dict[tuple[str, float], dict[str, dict]] = defaultdict(dict)
    for row in rows:
        by_line[(row["bookmaker_key"], row["point"])][row["side"]] = row

    paired = []
    for sides in by_line.values():
        if "Over" not in sides or "Under" not in sides:
            continue
        imp_over = 1.0 / sides["Over"]["price"]
        imp_under = 1.0 / sides["Under"]["price"]
        total = imp_over + imp_under
        over = dict(sides["Over"])
        under = dict(sides["Under"])
        over["fair_prob"] = imp_over / total
        under["fair_prob"] = imp_under / total
        paired.extend([over, under])
    return paired


def top_scores(score_probs: np.ndarray, max_each: int = 6, top: int = 5) -> list[tuple[str, float]]:
    """Top exact-score probabilities as ``[("1-1", 0.13), ...]``."""
    rows = []
    for i in range(max_each + 1):
        for j in range(max_each + 1):
            rows.append((f"{i}-{j}", float(score_probs[i, j])))
    return sorted(rows, key=lambda x: x[1], reverse=True)[:top]


def build_report(prop_data: dict, model, water_min: float = 0.85, water_max: float = 1.25):
    """Return ``(markdown, csv_rows)`` for collected event props."""
    lines = [
        "# 中国时间世界杯主盘口候选",
        "",
        (f"筛选：decimal {1 + water_min:.2f}-{1 + water_max:.2f} "
         f"（约港赔水位 {water_min:.2f}-{water_max:.2f}）。进球大小球用仓库模型估算 EV；"
         "角球/罚牌只用市场去水概率排序，暂不是独立模型。"),
        "",
    ]
    csv_rows = []
    for event in prop_data.values():
        home, away = event["home"], event["away"]
        score_probs, xgh, xga = score_matrix(model, home, away)
        pmf = total_pmf(score_probs)

        lines.append(f"## {home} vs {away}")
        lines.append(f"xG: {home} {xgh:.2f} - {away} {xga:.2f}")
        lines.append("")

        goal_rows = []
        if "alternate_totals" in event["markets"]:
            for row in paired_market_rows(flatten_market(event["markets"]["alternate_totals"],
                                                         "alternate_totals")):
                if not (water_min <= row["water"] <= water_max):
                    continue
                row.update(asian_total_ev(pmf, row["side"], row["point"], row["price"]))
                row["kind"] = "goals"
                row["match"] = f"{home} vs {away}"
                goal_rows.append(row)
                csv_rows.append(row)
        goal_rows = sorted(goal_rows, key=lambda r: r["ev"], reverse=True)[:3]
        lines += _goal_table(goal_rows)

        for label, key, unit in (("角球", "alternate_totals_corners", "corners"),
                                 ("罚牌", "alternate_totals_cards", "cards")):
            market_rows = []
            if key in event["markets"]:
                market_rows = paired_market_rows(flatten_market(event["markets"][key], key))
                market_rows = [r for r in market_rows if water_min <= r["water"] <= water_max]
                for row in market_rows:
                    row["kind"] = label
                    row["match"] = f"{home} vs {away}"
                    csv_rows.append(row)
                market_rows = sorted(market_rows,
                                     key=lambda r: (r["fair_prob"], -abs(r["price"] - 1.95)),
                                     reverse=True)[:3]
            lines += _market_table(label, unit, market_rows)

        lines.append("")
        lines.append("**波胆 Top 5（模型概率，未取到盘口）**")
        lines.append(", ".join(f"{score} {prob * 100:.1f}%"
                               for score, prob in top_scores(score_probs)))
        lines.append("")
    return "\n".join(lines), csv_rows


def _goal_table(rows: list[dict]) -> list[str]:
    out = [
        "**大小球（模型 EV 排序）**",
        "| 选择 | 水位 | 庄家 | 模型胜率 | Push | EV |",
        "|---|---:|---|---:|---:|---:|",
    ]
    if not rows:
        return out + ["| 无 | | | | | |", ""]
    for row in rows:
        out.append(f"| {row['side']} {row['point']:g} | {row['water']:.2f} | "
                   f"{row['bookmaker']} | {row['model_win'] * 100:.1f}% | "
                   f"{row['push'] * 100:.1f}% | {row['ev'] * 100:+.1f}% |")
    return out + [""]


def _market_table(label: str, unit: str, rows: list[dict]) -> list[str]:
    out = [
        f"**{label}（市场共识排序）**",
        "| 选择 | 水位 | 庄家 | 市场去水概率 |",
        "|---|---:|---|---:|",
    ]
    if not rows:
        return out + ["| 无 | | | |", ""]
    for row in rows:
        out.append(f"| {row['side']} {row['point']:g} {unit} | {row['water']:.2f} | "
                   f"{row['bookmaker']} | {row['fair_prob'] * 100:.1f}% |")
    return out + [""]


def write_csv(path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted(set().union(*(row.keys() for row in rows))) if rows else []
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_prop_data(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
