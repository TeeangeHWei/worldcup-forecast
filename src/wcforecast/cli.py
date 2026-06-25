"""Command-line interface for forecasts, odds snapshots, quota checks, and prop reports."""
from __future__ import annotations

import argparse
from pathlib import Path


from . import corners, data, markets, predict
from . import model as model_mod
from . import props as props_mod
from . import ratings, simulate
from .teams import HOSTS, INDEX

CUTOFF_2026 = "2026-06-11"
CACHE_MODEL = data.CACHE / "model_2026.pkl"
DEFAULT_ODDS_SNAPSHOT = data.DATA_DIR / "market" / "odds_snapshots.csv"


def _max_age_seconds(hours: float) -> float:
    return max(0.0, float(hours) * 3600.0)


def _quota_line(meta: dict | None) -> str:
    if not meta:
        return ""
    quota = meta.get("quota") or meta
    parts = []
    for key, label in (("x-requests-last", "last"),
                       ("x-requests-used", "used"),
                       ("x-requests-remaining", "remaining")):
        if key in quota:
            parts.append(f"{label}={quota[key]}")
    return ", ".join(parts)


def _print_cache_and_quota(meta: dict, regions: str, markets_: str = "h2h") -> None:
    cost = markets.estimate_usage_cost(regions, markets_)
    if meta.get("cached"):
        age_minutes = meta.get("cache_age_seconds", 0.0) / 60.0
        print(f"[odds] used cache ({age_minutes:.1f} min old); estimated fresh cost={cost} credits")
    else:
        print(f"[odds] fetched fresh; estimated cost={cost} credits")
    q = _quota_line(meta)
    if q:
        print(f"[quota] {q}")


def _build_2026_model(refit: bool = False):
    """Fit (or load) the 2026 forward model: FIFA+squad anchor, recency-weighted, DC."""
    results = data.load_results()
    fifa = data.load_fifa_snapshot()
    squad = data.load_squad_values()
    s = ratings.structural_index(CUTOFF_2026, results, fifa=fifa, squad=squad)
    if CACHE_MODEL.exists() and not refit:
        return model_mod.PoissonModel.load(CACHE_MODEL), s
    matches = data.load_matches(start="2006-01-01", cutoff=CUTOFF_2026)
    weights = ratings.recency_weights(matches, CUTOFF_2026)
    print(f"[fit] training on {len(matches)} matches (this takes ~30s)...")
    m = model_mod.fit(matches, s, weights=weights, dixon_coles=True)
    data.CACHE.mkdir(parents=True, exist_ok=True)
    m.save(CACHE_MODEL)
    return m, s


def cmd_forecast(args):
    m, s = _build_2026_model(args.refit)
    main = simulate.champion_probabilities(m, s, n_sims=args.sims)

    # Independent structural ("Klement") line: strengths from the prior only.
    post = m.idata.posterior
    ka, kd = float(post["ka"].mean()), float(post["kd"].mean())
    mu, ha = float(post["mu"].mean()), float(post["home_adv"].mean())
    ind = simulate.monte_carlo(ka * s, kd * s, mu, ha, s, n_sims=args.sims, seed=11)
    ind_map = dict(zip(ind["team"], ind["champion"]))

    print(f"\n2026 World Cup — champion probability (Monte Carlo, {args.sims:,} sims)\n")
    print(f"  {'team':24}{'accuracy %':>12}{'independent %':>15}")
    print("  " + "-" * 51)
    for _, row in main.head(args.top).iterrows():
        print(f"  {row['team']:24}{row['champion']:>12.1f}{ind_map.get(row['team'], 0):>15.1f}")
    print("\n  accuracy = FIFA+squad anchor + data; independent = structural prior only "
          "(market-free).\n  See docs/FINDINGS.md for what is and isn't validated.")


def cmd_predict(args):
    m, _ = _build_2026_model(args.refit)
    home, away = args.home, args.away
    if home not in INDEX or away not in INDEX:
        raise SystemExit(f"unknown team(s); valid names e.g.: {', '.join(list(INDEX)[:6])} ...")
    hnn = 0.0 if args.neutral else (1.0 if home in HOSTS else 0.0)
    raw = m.match_probs(home, away, home_advantage=hnn)
    cal = predict.calibrate(raw)
    venue = "neutral" if hnn == 0.0 else f"{home} at home"
    print(f"\n{home} vs {away}  ({venue})")
    print(f"  {'':10}{'home':>8}{'draw':>8}{'away':>8}")
    print(f"  {'raw':10}{raw[0]:>8.2f}{raw[1]:>8.2f}{raw[2]:>8.2f}")
    print(f"  {'calibrated':10}{cal[0]:>8.2f}{cal[1]:>8.2f}{cal[2]:>8.2f}")


def cmd_validate(args):
    from . import validate
    df = validate.scorecard()
    print("\nOut-of-sample scorecard (locked test window 2024-01 → 2026-06)\n")
    print(df.to_string(index=False))
    print("\nLower log_loss/rps/brier = better. 'vs_elo' shows the paired-bootstrap 95% CI.")


def cmd_odds(args):
    games, meta = markets.bookmaker_games(
        regions=args.regions,
        use_cache=not args.fresh,
        max_age=_max_age_seconds(args.stale_after_hours),
        return_meta=True,
    )
    _print_cache_and_quota(meta, args.regions)
    print(f"\nBookmaker consensus 1X2 (de-vigged) — {len(games)} upcoming matches\n")
    print(f"  {'kickoff (UTC)':20}{'match':40}{'books':>6}{'  home/draw/away':>18}")
    print("  " + "-" * 84)
    for g in games:
        ph, pd_, pa = g["p1x2"]
        ko = (g["kickoff"] or "").replace("T", " ").replace(":00Z", "")
        print(f"  {ko:20}{g['home_team'] + ' v ' + g['away_team']:40}{g['n_books']:>6}"
              f"   {ph:.2f}/{pd_:.2f}/{pa:.2f}")


def cmd_collect_odds(args):
    n, path, meta = markets.collect_bookmaker_snapshots(
        regions=args.regions,
        out=args.out,
        use_cache=not args.fresh,
        max_age=_max_age_seconds(args.stale_after_hours),
        return_meta=True,
    )
    _print_cache_and_quota(meta, args.regions)
    if path is None:
        print(f"Collected {n} bookmaker 1X2 rows.")
    else:
        print(f"Appended {n} bookmaker 1X2 rows to {path}.")


def cmd_quota(args):
    quota = markets.quota_status()
    q = _quota_line(quota)
    print(f"The Odds API quota: {q or 'quota headers not returned'}")
    print("Checked via /sports, which The Odds API documents as zero-cost.")


def cmd_collect_props(args):
    path = markets.collect_prop_markets(
        date_cn=args.date_cn,
        regions=args.regions,
        out=args.out,
    )
    print(f"Collected prop markets into {path}.")


def cmd_props_report(args):
    prop_path = args.props_in or str(data.DATA_DIR / "market" /
                                    f"event_props_{args.date_cn}_cn.json")
    md_out = args.out or str(data.DATA_DIR / "market" / f"props_report_{args.date_cn}_cn.md")
    csv_out = args.csv or str(data.DATA_DIR / "market" /
                              f"props_candidates_{args.date_cn}_cn.csv")
    model, _ = _build_2026_model(args.refit)
    markdown, rows = props_mod.build_report(
        props_mod.load_prop_data(prop_path),
        model,
        water_min=args.water_min,
        water_max=args.water_max,
    )
    Path(md_out).parent.mkdir(parents=True, exist_ok=True)
    Path(md_out).write_text(markdown, encoding="utf-8")
    props_mod.write_csv(csv_out, rows)
    print(f"Wrote {md_out}")
    print(f"Wrote {csv_out}")


def cmd_corners_train(args):
    df = corners.load_corner_training(refresh=args.refresh)
    cm = corners.fit_corner_model(df)
    s = corners.model_summary(cm)
    print("\nCorner model training data")
    print(f"  matches: {len(df)}")
    print(f"  teams:   {s['n_teams']}")
    print(f"  mean total corners: {s['total_mean']:.2f}")
    print(f"  total-corner variance: {s['total_var']:.2f}")
    print(f"  cache: {corners.CORNER_CACHE}")


def _print_corner_eval(label: str, out: dict, water: float) -> None:
    print(f"  {label:24} 水{water:.2f}  命中 {out['model_win'] * 100:5.1f}%"
          f"  走 {out['push'] * 100:5.1f}%  EV {out['ev'] * 100:+6.1f}%")


def cmd_corners_eval(args):
    cm = corners.fit_corner_model()
    pressure_share = None
    if not args.no_pressure:
        gm, _ = _build_2026_model(False)
        score_probs, xgh, xga = props_mod.score_matrix(gm, args.home, args.away)
        del score_probs
        pressure_share = xgh / max(xgh + xga, 1e-9)
    lam_h, lam_a = cm.expected(args.home, args.away, pressure_share=pressure_share,
                               pressure_weight=args.pressure_weight)
    print(f"\n{args.home} vs {args.away} corner model")
    print(f"  expected corners: {args.home} {lam_h:.2f} - {args.away} {lam_a:.2f}"
          f"  total {lam_h + lam_a:.2f}")
    if pressure_share is not None:
        print(f"  pressure input: {args.home} xG share {pressure_share * 100:.1f}%"
              f"  weight {args.pressure_weight:.2f}")
    for spec in args.total:
        side, line, water = spec.split(":")
        out = corners.total_ev(cm, args.home, args.away, side, float(line), float(water),
                               pressure_share=pressure_share,
                               pressure_weight=args.pressure_weight)
        _print_corner_eval(f"{'大' if side == 'Over' else '小'} {float(line):g} 角球",
                           out, float(water))
    for spec in args.handicap:
        side, line, water = spec.split(":")
        out = corners.handicap_ev(cm, args.home, args.away, side, float(line), float(water),
                                  pressure_share=pressure_share,
                                  pressure_weight=args.pressure_weight)
        _print_corner_eval(f"{side} {float(line):+g} 角球", out, float(water))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="wcforecast",
                                 description="Structural + Bayesian World Cup forecaster.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("forecast", help="champion probabilities (dual-track)")
    f.add_argument("--sims", type=int, default=20000)
    f.add_argument("--top", type=int, default=16)
    f.add_argument("--refit", action="store_true", help="refit instead of using the cache")
    f.set_defaults(func=cmd_forecast)

    p = sub.add_parser("predict", help="single-match 1X2 probabilities")
    p.add_argument("home")
    p.add_argument("away")
    p.add_argument("--neutral", action="store_true", help="force a neutral venue")
    p.add_argument("--refit", action="store_true")
    p.set_defaults(func=cmd_predict)

    v = sub.add_parser("validate", help="out-of-sample scorecard with significance")
    v.set_defaults(func=cmd_validate)

    o = sub.add_parser("odds", help="live bookmaker consensus odds (needs ODDS_API_KEY)")
    o.add_argument("--regions", default="eu,uk")
    o.add_argument("--stale-after-hours", type=float, default=6.0,
                   help="refresh API cache only after this many hours")
    o.add_argument("--fresh", action="store_true",
                   help="bypass the local API response cache")
    o.set_defaults(func=cmd_odds)

    co = sub.add_parser("collect-odds",
                        help="append bookmaker 1X2 odds snapshots for later training")
    co.add_argument("--regions", default="eu,uk",
                    help="The Odds API regions, e.g. eu,uk,us,au")
    co.add_argument("--out", default=str(DEFAULT_ODDS_SNAPSHOT),
                    help="CSV path for appended snapshots")
    co.add_argument("--stale-after-hours", type=float, default=6.0,
                    help="refresh API cache only after this many hours")
    co.add_argument("--fresh", action="store_true",
                    help="bypass the local API response cache")
    co.set_defaults(func=cmd_collect_odds)

    q = sub.add_parser("quota", help="show The Odds API usage credits without odds cost")
    q.set_defaults(func=cmd_quota)

    cp = sub.add_parser("collect-props",
                        help="collect event-level totals/corners/cards markets by China date")
    cp.add_argument("--date-cn", required=True, help="China date, e.g. 2026-06-26")
    cp.add_argument("--regions", default="eu")
    cp.add_argument("--out", default=None)
    cp.set_defaults(func=cmd_collect_props)

    pr = sub.add_parser("props-report",
                        help="build a totals/corners/cards/correct-score prop report")
    pr.add_argument("--date-cn", required=True, help="China date, e.g. 2026-06-26")
    pr.add_argument("--props-in", default=None,
                    help="JSON from collect-props")
    pr.add_argument("--out", default=None,
                    help="Markdown report path")
    pr.add_argument("--csv", default=None,
                    help="CSV candidate path")
    pr.add_argument("--water-min", type=float, default=0.85,
                    help="minimum HK water, e.g. 0.85 means decimal >= 1.85")
    pr.add_argument("--water-max", type=float, default=1.25,
                    help="maximum HK water for main-line reporting")
    pr.add_argument("--refit", action="store_true")
    pr.set_defaults(func=cmd_props_report)

    ct = sub.add_parser("corners-train",
                        help="build/cache StatsBomb open-data corner training set")
    ct.add_argument("--refresh", action="store_true")
    ct.set_defaults(func=cmd_corners_train)

    ce = sub.add_parser("corners-eval",
                        help="evaluate corner totals/handicaps with the corner model")
    ce.add_argument("home")
    ce.add_argument("away")
    ce.add_argument("--total", action="append", default=[],
                    help="side:line:water, e.g. Over:9:0.89")
    ce.add_argument("--handicap", action="append", default=[],
                    help="team:line:water, e.g. Curaçao:4.5:0.85")
    ce.add_argument("--no-pressure", action="store_true",
                    help="do not adjust corner share with the goal model's xG share")
    ce.add_argument("--pressure-weight", type=float, default=0.8,
                    help="blend weight for xG pressure share in team corner split")
    ce.set_defaults(func=cmd_corners_eval)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
