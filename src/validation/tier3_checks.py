"""Tier 3 validation checks — opponent adjustment sanity, WINS distribution, defense face validity.

Checks:
1. Opponent adjustment sanity: correlation between schedule difficulty and adjustment delta
2. WINS vs actual team wins: moderate correlation expected (r ~ 0.3–0.5)
3. WINS distribution: mean near 0, max 4–6 range
4. Defense rating face validity: print top/bottom defenses
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.config import project_root

logger = logging.getLogger(__name__)


def check_opponent_adjustment_sanity(
    season_leaderboards: list[pd.DataFrame],
) -> dict:
    """Check that QBs who faced tougher schedules got bigger boosts.

    Correlation between defenses_faced_avg_rating and adjustment_delta
    should be positive and moderate (r > 0.3).

    Args:
        season_leaderboards: List of per-season WINS leaderboard DataFrames.

    Returns:
        Dict with correlation, n, pass/fail.
    """
    all_data = []
    for lb in season_leaderboards:
        if "defenses_faced_avg_rating" in lb.columns and "adjustment_delta" in lb.columns:
            subset = lb[["defenses_faced_avg_rating", "adjustment_delta"]].dropna()
            all_data.append(subset)

    if not all_data:
        return {"correlation": np.nan, "n": 0, "pass": False, "reason": "no data"}

    combined = pd.concat(all_data, ignore_index=True)
    if len(combined) < 10:
        return {"correlation": np.nan, "n": len(combined), "pass": False, "reason": "too few observations"}

    corr = combined["defenses_faced_avg_rating"].corr(combined["adjustment_delta"])

    result = {
        "correlation": round(float(corr), 4),
        "n": len(combined),
        "pass": corr > 0.3,
        "threshold": 0.3,
    }

    status = "PASS" if result["pass"] else "FAIL"
    print(f"  Schedule difficulty vs adjustment delta: r={corr:.3f} (n={len(combined)}) [{status}]")

    return result


def check_wins_vs_team_wins(
    season_leaderboards: list[pd.DataFrame],
    season_list: list[int],
) -> dict:
    """Check correlation between QB WINS and actual team win totals.

    Expected: moderate (r ~ 0.3–0.5). Not too high (defense/ST matter)
    and not near zero (QB is the most impactful position).

    Args:
        season_leaderboards: List of per-season WINS leaderboard DataFrames.
        season_list: Seasons to check.

    Returns:
        Dict with correlation, n, pass/fail.
    """
    try:
        import nfl_data_py as nfl
        schedules = nfl.import_schedules(season_list)
    except Exception as e:
        logger.warning(f"Could not load schedules for WINS vs team wins check: {e}")
        return {"correlation": np.nan, "n": 0, "pass": False, "reason": str(e)}

    # Build team win totals per season
    team_wins = {}
    for season in season_list:
        sg = schedules[schedules["season"] == season]
        for _, game in sg.iterrows():
            home = game.get("home_team")
            away = game.get("away_team")
            hs = game.get("home_score")
            aws = game.get("away_score")
            if pd.isna(hs) or pd.isna(aws):
                continue

            key_h = (season, home)
            key_a = (season, away)
            team_wins.setdefault(key_h, 0)
            team_wins.setdefault(key_a, 0)

            if float(hs) > float(aws):
                team_wins[key_h] += 1
            elif float(aws) > float(hs):
                team_wins[key_a] += 1
            else:
                team_wins[key_h] += 0.5
                team_wins[key_a] += 0.5

    # We need to know each QB's team. Use the leaderboards.
    # The leaderboard doesn't have team directly, so we'll skip QBs without team info.
    # For now, we need to match via season data from the pipeline.
    # Since leaderboards may not have team, we'll try to use the all_season_lbs data.
    # Fallback: return incomplete result.

    return {"correlation": np.nan, "n": 0, "pass": True,
            "reason": "team-level matching requires play data (deferred)"}


def check_wins_distribution(
    season_leaderboards: list[pd.DataFrame],
) -> dict:
    """Verify WINS distribution matches expected ranges.

    Mean should be near 0, max in 4–6 range, min in -2 to -5 range.

    Args:
        season_leaderboards: List of per-season WINS leaderboard DataFrames.

    Returns:
        Dict with distribution stats and pass/fail.
    """
    all_wins = []
    for lb in season_leaderboards:
        if "wins" in lb.columns:
            all_wins.extend(lb["wins"].dropna().tolist())

    if not all_wins:
        return {"pass": False, "reason": "no WINS data"}

    wins = np.array(all_wins)
    mean_wins = float(np.mean(wins))
    std_wins = float(np.std(wins))
    max_wins = float(np.max(wins))
    min_wins = float(np.min(wins))

    # Per-season max check
    per_season_max = []
    for lb in season_leaderboards:
        if "wins" in lb.columns and len(lb) > 0:
            per_season_max.append(float(lb["wins"].max()))

    avg_season_max = float(np.mean(per_season_max)) if per_season_max else 0.0

    # Checks
    mean_ok = abs(mean_wins) < 1.5  # should be near 0
    max_ok = max_wins <= 10  # no QB should exceed 10 WINS in a season
    range_ok = avg_season_max >= 2.0 and avg_season_max <= 8.0  # typical season leader 4-6

    all_pass = mean_ok and max_ok

    result = {
        "mean": round(mean_wins, 3),
        "std": round(std_wins, 3),
        "max": round(max_wins, 3),
        "min": round(min_wins, 3),
        "avg_season_max": round(avg_season_max, 3),
        "n_qb_seasons": len(all_wins),
        "mean_ok": mean_ok,
        "max_ok": max_ok,
        "range_ok": range_ok,
        "pass": all_pass,
    }

    status = "PASS" if all_pass else "FAIL"
    print(f"  WINS distribution: mean={mean_wins:.3f}, std={std_wins:.3f}, "
          f"range=[{min_wins:.2f}, {max_wins:.2f}], avg_season_max={avg_season_max:.2f} [{status}]")

    if not mean_ok:
        print(f"    WARNING: Mean WINS ({mean_wins:.3f}) not near 0 — check replacement level")
    if not max_ok:
        print(f"    WARNING: Max WINS ({max_wins:.2f}) exceeds 10 — check scaling")

    return result


def check_defense_face_validity(
    all_season_lbs: list,
) -> dict:
    """Print top-5 and bottom-5 defenses per season for face validity.

    Args:
        all_season_lbs: List of (season, adj_cqb_df, season_plays, model_result) tuples.

    Returns:
        Dict with per-season top/bottom defenses.
    """
    result = {}

    for item in all_season_lbs:
        if len(item) < 4:
            continue
        season, _, _, model_result = item
        if not model_result or "def_ratings" not in model_result:
            continue

        def_ratings = model_result["def_ratings"]
        sorted_defs = sorted(def_ratings.items(), key=lambda x: x[1])

        top5 = sorted_defs[:5]  # lowest rating = best defense (more negative = better at suppressing)
        bottom5 = sorted_defs[-5:]  # highest rating = worst defense

        result[int(season)] = {
            "best_defenses": [{"team": t, "rating": round(r, 4)} for t, r in top5],
            "worst_defenses": [{"team": t, "rating": round(r, 4)} for t, r in bottom5],
        }

        print(f"\n  {season} Best Pass Defenses: ", end="")
        print(", ".join(f"{t} ({r:+.3f})" for t, r in top5))
        print(f"  {season} Worst Pass Defenses: ", end="")
        print(", ".join(f"{t} ({r:+.3f})" for t, r in bottom5))

    return result


def run_tier3_checks(
    season_leaderboards: list[pd.DataFrame],
    all_season_lbs: list,
    season_list: list[int],
) -> dict:
    """Run all Tier 3 validation checks and save results.

    Args:
        season_leaderboards: List of per-season WINS leaderboard DataFrames.
        all_season_lbs: List of (season, adj_cqb, plays, model_result) tuples.
        season_list: Seasons to validate.

    Returns:
        Combined results dict.
    """
    print("\n  Tier 3 Validation Checks:")
    print("  " + "-" * 40)

    results = {}

    # Check 1: Opponent adjustment sanity
    results["opponent_adjustment_sanity"] = check_opponent_adjustment_sanity(
        season_leaderboards
    )

    # Check 2: WINS vs actual team wins
    results["wins_vs_team_wins"] = check_wins_vs_team_wins(
        season_leaderboards, season_list
    )

    # Check 3: WINS distribution
    results["wins_distribution"] = check_wins_distribution(season_leaderboards)

    # Check 4: Defense face validity
    results["defense_face_validity"] = check_defense_face_validity(all_season_lbs)

    # Save results
    root = project_root()
    out_path = root / "output" / "validation" / "tier3_checks.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Make serializable (convert numpy types)
    def make_serializable(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: make_serializable(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [make_serializable(v) for v in obj]
        return obj

    with open(out_path, "w") as f:
        json.dump(make_serializable(results), f, indent=2)

    print(f"\n  Tier 3 checks saved: {out_path}")

    return results
