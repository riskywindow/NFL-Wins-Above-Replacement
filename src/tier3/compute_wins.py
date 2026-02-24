"""WINS (Wins over Individual at Nexus of Schedule) — Tier 3 capstone.

Converts opponent-adjusted cQB into wins above replacement.

Formula:
    cqb_above_replacement = adjusted_cqb - replacement_cqb
    points_per_cqb_point = league_avg_points_per_dropback / 100
    par_per_play = cqb_above_replacement * points_per_cqb_point
    par_total = par_per_play * total_dropbacks
    WINS = par_total / points_per_marginal_win
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.schema import COL
from src.utils.config import project_root
from src.utils.io import write_csv

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Points-per-marginal-win derivation
# ---------------------------------------------------------------------------

def derive_points_per_win_empirical(
    seasons: list[int],
    default_value: float = 22.5,
    max_deviation: float = 0.15,
) -> dict:
    """Empirically derive points per marginal win from NFL schedule data.

    Fits: wins = intercept + slope * point_differential
    Then: points_per_marginal_win = 1 / slope

    Args:
        seasons: Seasons to include in the regression.
        default_value: Fallback if empirical derivation fails.
        max_deviation: Max fractional deviation from default before flagging.

    Returns:
        Dict with points_per_win, slope, intercept, r_squared, n_teams, source.
    """
    try:
        import nfl_data_py as nfl
        schedules = nfl.import_schedules(seasons)
    except Exception as e:
        logger.warning(f"Could not load schedule data: {e}. Using default {default_value}")
        return {
            "points_per_win": default_value,
            "source": "default",
            "reason": str(e),
        }

    # Compute team-season records and point differentials
    team_records = []
    for season in seasons:
        season_games = schedules[schedules["season"] == season]
        if len(season_games) == 0:
            continue

        # Process home and away results
        for _, game in season_games.iterrows():
            home = game.get("home_team")
            away = game.get("away_team")
            home_score = game.get("home_score")
            away_score = game.get("away_score")

            if pd.isna(home_score) or pd.isna(away_score):
                continue

            home_score = float(home_score)
            away_score = float(away_score)

            team_records.append({
                "season": season,
                "team": home,
                "points_for": home_score,
                "points_against": away_score,
                "win": 1.0 if home_score > away_score else (0.5 if home_score == away_score else 0.0),
            })
            team_records.append({
                "season": season,
                "team": away,
                "points_for": away_score,
                "points_against": home_score,
                "win": 1.0 if away_score > home_score else (0.5 if home_score == away_score else 0.0),
            })

    if not team_records:
        logger.warning("No game records found. Using default points-per-win.")
        return {"points_per_win": default_value, "source": "default"}

    df = pd.DataFrame(team_records)

    # Aggregate to team-season level
    team_seasons = df.groupby(["season", "team"]).agg(
        total_pf=("points_for", "sum"),
        total_pa=("points_against", "sum"),
        wins=("win", "sum"),
    ).reset_index()

    team_seasons["point_diff"] = team_seasons["total_pf"] - team_seasons["total_pa"]

    # Fit linear regression: wins = intercept + slope * point_differential
    from sklearn.linear_model import LinearRegression

    X = team_seasons["point_diff"].values.reshape(-1, 1)
    y = team_seasons["wins"].values

    reg = LinearRegression()
    reg.fit(X, y)

    slope = float(reg.coef_[0])
    intercept = float(reg.intercept_)
    r_squared = float(reg.score(X, y))

    if abs(slope) < 1e-10:
        logger.warning("Slope near zero — using default points-per-win")
        return {"points_per_win": default_value, "source": "default"}

    points_per_win = 1.0 / slope

    # Sanity check
    deviation = abs(points_per_win - default_value) / default_value
    flagged = deviation > max_deviation

    if flagged:
        logger.warning(
            f"Empirical points-per-win ({points_per_win:.1f}) deviates "
            f"{deviation:.1%} from default ({default_value}). Flagged."
        )

    result = {
        "points_per_win": round(points_per_win, 2),
        "slope": round(slope, 6),
        "intercept": round(intercept, 3),
        "r_squared": round(r_squared, 4),
        "n_team_seasons": len(team_seasons),
        "source": "empirical",
        "flagged": flagged,
        "deviation_from_default": round(deviation, 4),
    }

    logger.info(
        f"Empirical points-per-win: {points_per_win:.2f} "
        f"(slope={slope:.6f}, R²={r_squared:.4f}, n={len(team_seasons)})"
    )

    return result


def compute_league_avg_points_per_dropback(
    plays: pd.DataFrame,
    weight_lookup: dict[str, float],
) -> float:
    """Compute league-average points per dropback for a season.

    This is the scaling factor that anchors the cQB index to real point values.

    Args:
        plays: Play-level DataFrame (passing plays, single season).
        weight_lookup: Bucket -> normalized weight mapping.

    Returns:
        Points per dropback (expected ~0.35–0.45).
    """
    from src.data.schema import DCOL

    df = plays[plays[COL.PASSER_PLAYER_ID].notna()].copy()

    if len(df) == 0:
        return 0.40  # fallback

    # Use air-adjusted buckets if available
    if DCOL.OUTCOME_BUCKET_AIR in df.columns:
        bucket_col = DCOL.OUTCOME_BUCKET_AIR
    else:
        bucket_col = DCOL.OUTCOME_BUCKET

    play_values = df[bucket_col].map(weight_lookup).fillna(0.0)
    avg_ppd = float(play_values.mean())

    logger.info(f"League avg points per dropback: {avg_ppd:.4f}")
    return avg_ppd


# ---------------------------------------------------------------------------
# WINS calculation
# ---------------------------------------------------------------------------

def compute_wins(
    adjusted_cqb_df: pd.DataFrame,
    replacement_cqb: float,
    league_avg_ppd: float,
    points_per_win: float = 22.5,
) -> pd.DataFrame:
    """Compute WINS for each QB.

    Args:
        adjusted_cqb_df: DataFrame with player_id, adjusted_cqb, total_plays.
        replacement_cqb: Replacement-level cQB from calibration.
        league_avg_ppd: League avg points per dropback for cQB point scaling.
        points_per_win: Points per marginal win.

    Returns:
        DataFrame with WINS decomposition columns.
    """
    df = adjusted_cqb_df.copy()

    if len(df) == 0:
        return pd.DataFrame()

    # Step 1: cQB above replacement
    df["cqb_above_replacement"] = df["adjusted_cqb"] - replacement_cqb

    # Step 2: Convert cQB points to actual point value per play
    # cQB is indexed to 100 = league avg. Points per cQB point:
    points_per_cqb_point = league_avg_ppd / 100.0

    df["par_per_play"] = df["cqb_above_replacement"] * points_per_cqb_point

    # Step 3: Total points above replacement
    df["par_total"] = df["par_per_play"] * df["total_plays"]

    # Step 4: Convert to wins
    df["wins"] = df["par_total"] / points_per_win

    # Sanity check
    max_wins = df["wins"].max()
    min_wins = df["wins"].min()
    if max_wins > 10 or min_wins < -10:
        logger.warning(
            f"WINS range [{min_wins:.1f}, {max_wins:.1f}] exceeds expected ±10. "
            f"Check scaling: replacement_cqb={replacement_cqb:.1f}, "
            f"ppd={league_avg_ppd:.4f}, ppw={points_per_win:.1f}"
        )

    return df


# ---------------------------------------------------------------------------
# Leaderboard assembly
# ---------------------------------------------------------------------------

def build_season_leaderboard(
    wins_df: pd.DataFrame,
    season: int,
) -> pd.DataFrame:
    """Build the full WINS leaderboard for a single season.

    Args:
        wins_df: DataFrame from compute_wins() with all decomposition columns.
        season: Season year.

    Returns:
        Leaderboard DataFrame with transparent decomposition.
    """
    df = wins_df.copy()
    df["season"] = season

    # Rank columns
    df = df.sort_values("wins", ascending=False).reset_index(drop=True)
    df["rank_wins"] = df.index + 1

    if "raw_cqb" in df.columns:
        df["rank_raw_cqb"] = df["raw_cqb"].rank(ascending=False, method="min").astype(int)

    df["rank_adjusted_cqb"] = df["adjusted_cqb"].rank(ascending=False, method="min").astype(int)

    # Select output columns in spec order
    cols = [
        "player_id", "player_name", "season",
        "total_plays", "raw_cqb", "adjusted_cqb",
        "defenses_faced_avg_rating", "adjustment_delta",
        "cqb_above_replacement", "par_per_play", "par_total", "wins",
        "rank_wins", "rank_raw_cqb", "rank_adjusted_cqb",
    ]
    available = [c for c in cols if c in df.columns]
    return df[available]


def build_career_leaderboard(
    all_season_lbs: list[pd.DataFrame],
) -> pd.DataFrame:
    """Build career WINS accumulator across multiple seasons.

    Args:
        all_season_lbs: List of per-season WINS leaderboard DataFrames.

    Returns:
        Career WINS DataFrame.
    """
    if not all_season_lbs:
        return pd.DataFrame()

    combined = pd.concat(all_season_lbs, ignore_index=True)

    if len(combined) == 0:
        return pd.DataFrame()

    career = combined.groupby("player_id").agg(
        player_name=("player_name", "first"),
        seasons_active=("season", "nunique"),
        total_dropbacks=("total_plays", "sum"),
        career_wins=("wins", "sum"),
        avg_wins_per_season=("wins", "mean"),
        best_season_wins=("wins", "max"),
        worst_season_wins=("wins", "min"),
    ).reset_index()

    career = career.sort_values("career_wins", ascending=False).reset_index(drop=True)

    return career


# ---------------------------------------------------------------------------
# Export helpers
# ---------------------------------------------------------------------------

def save_season_leaderboard(lb: pd.DataFrame, season: int) -> Path:
    """Save season WINS leaderboard to CSV.

    Args:
        lb: Season leaderboard DataFrame.
        season: Season year.

    Returns:
        Path to saved CSV.
    """
    root = project_root()
    path = root / "output" / "leaderboards" / f"wins_{season}.csv"
    write_csv(lb, path)
    logger.info(f"WINS leaderboard saved: {path}")
    return path


def save_career_leaderboard(lb: pd.DataFrame) -> Path:
    """Save career WINS leaderboard to CSV.

    Args:
        lb: Career leaderboard DataFrame.

    Returns:
        Path to saved CSV.
    """
    root = project_root()
    path = root / "output" / "leaderboards" / "career_wins.csv"
    write_csv(lb, path)
    logger.info(f"Career WINS leaderboard saved: {path}")
    return path


def save_defense_leaderboard(lb: pd.DataFrame, season: int) -> Path:
    """Save defense ratings leaderboard to CSV.

    Args:
        lb: Defense leaderboard DataFrame.
        season: Season year.

    Returns:
        Path to saved CSV.
    """
    root = project_root()
    path = root / "output" / "leaderboards" / f"defense_ratings_{season}.csv"
    write_csv(lb, path)
    logger.info(f"Defense ratings leaderboard saved: {path}")
    return path


# ---------------------------------------------------------------------------
# Console printing
# ---------------------------------------------------------------------------

def print_wins_top_n(lb: pd.DataFrame, season: int, n: int = 10) -> None:
    """Pretty-print the top N QBs by WINS for a season.

    Args:
        lb: Season WINS leaderboard.
        season: Season year.
        n: Number to show.
    """
    top = lb.head(n)

    print(f"\n{'='*80}")
    print(f"  TOP {n} WINS — {season}")
    print(f"{'='*80}")
    print(f"  {'Rank':<5} {'Player':<22} {'DB':>5} {'adjCQB':>7} "
          f"{'rawCQB':>7} {'Delta':>6} {'PAR':>7} {'WINS':>7}")
    print(f"  {'-'*5} {'-'*22} {'-'*5} {'-'*7} "
          f"{'-'*7} {'-'*6} {'-'*7} {'-'*7}")

    for _, row in top.iterrows():
        raw = row.get("raw_cqb", np.nan)
        raw_str = f"{raw:>7.1f}" if not np.isnan(raw) else "    N/A"
        delta = row.get("adjustment_delta", np.nan)
        delta_str = f"{delta:>+6.1f}" if not np.isnan(delta) else "   N/A"
        par = row.get("par_total", 0)
        print(
            f"  {int(row['rank_wins']):<5} {row['player_name']:<22} "
            f"{int(row['total_plays']):>5} {row['adjusted_cqb']:>7.1f} "
            f"{raw_str} {delta_str} {par:>7.1f} {row['wins']:>+7.2f}"
        )
    print(f"{'='*80}\n")


def print_adjustment_movers(lb: pd.DataFrame, n: int = 5) -> None:
    """Print QBs who rose/fell most from opponent adjustment.

    Args:
        lb: Season WINS leaderboard with adjustment_delta.
        n: Number of risers/fallers to show.
    """
    if "adjustment_delta" not in lb.columns:
        return

    df = lb.dropna(subset=["adjustment_delta"])
    if len(df) == 0:
        return

    risers = df.nlargest(n, "adjustment_delta")
    fallers = df.nsmallest(n, "adjustment_delta")

    print(f"\n{'='*60}")
    print(f"  OPPONENT ADJUSTMENT IMPACT")
    print(f"{'='*60}")

    print(f"\n  BIGGEST RISERS (tough schedule):")
    for _, row in risers.iterrows():
        avg_def = row.get("defenses_faced_avg_rating", np.nan)
        def_str = f"avg_def={avg_def:+.3f}" if not np.isnan(avg_def) else ""
        print(
            f"    {row['player_name']:<22} "
            f"raw={row.get('raw_cqb', np.nan):>6.1f} -> adj={row['adjusted_cqb']:>6.1f} "
            f"({row['adjustment_delta']:>+5.1f})  {def_str}"
        )

    print(f"\n  BIGGEST FALLERS (weak schedule):")
    for _, row in fallers.iterrows():
        avg_def = row.get("defenses_faced_avg_rating", np.nan)
        def_str = f"avg_def={avg_def:+.3f}" if not np.isnan(avg_def) else ""
        print(
            f"    {row['player_name']:<22} "
            f"raw={row.get('raw_cqb', np.nan):>6.1f} -> adj={row['adjusted_cqb']:>6.1f} "
            f"({row['adjustment_delta']:>+5.1f})  {def_str}"
        )

    print(f"{'='*60}\n")
