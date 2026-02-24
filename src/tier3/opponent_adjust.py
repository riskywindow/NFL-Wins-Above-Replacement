"""Opponent adjustment via Ridge regression — Tier 3, Component 1.

Fits a regularized linear model per-season where each play's outcome
(wPV_partial_yac) is decomposed into QB ability + defense strength + home advantage.

Also provides an iterative schedule-adjustment fallback.

Output:
    - Per-QB opponent-adjusted ratings (β_QB)
    - Per-defense pass defense ratings (β_DEF)
    - Home-field advantage coefficient
    - Adjusted cQB on the 100-indexed scale
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import Ridge

from src.data.schema import COL, DCOL
from src.utils.config import project_root
from src.utils.constants import PASSING_BUCKETS, OutcomeBucket

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Design matrix construction
# ---------------------------------------------------------------------------

def _build_design_matrix(
    plays: pd.DataFrame,
    qb_ids: list[str],
    def_ids: list[str],
    include_home: bool = True,
) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Build the sparse design matrix for the ridge opponent model.

    Each row has exactly 3 non-zero entries: 1 QB indicator, 1 defense indicator,
    and 1 home/away indicator.

    Args:
        plays: Play-level DataFrame with passer_player_id, defteam, posteam,
               home_team columns.
        qb_ids: Ordered list of QB IDs (columns 0..n_qbs-1).
        def_ids: Ordered list of defense team IDs (columns n_qbs..n_qbs+n_defs-1).
        include_home: Whether to include a home/away indicator column.

    Returns:
        Tuple of (X_sparse, y) where X is a CSR matrix and y is the target array.
    """
    n_plays = len(plays)
    n_qbs = len(qb_ids)
    n_defs = len(def_ids)
    n_cols = n_qbs + n_defs + (1 if include_home else 0)

    qb_idx_map = {qb: i for i, qb in enumerate(qb_ids)}
    def_idx_map = {d: i + n_qbs for i, d in enumerate(def_ids)}

    rows = []
    cols = []
    vals = []

    passer_arr = plays[COL.PASSER_PLAYER_ID].values
    defteam_arr = plays[COL.DEFTEAM].values
    posteam_arr = plays[COL.POSTEAM].values
    home_arr = plays[COL.HOME_TEAM].values

    for i in range(n_plays):
        qb = passer_arr[i]
        defense = defteam_arr[i]

        qb_col = qb_idx_map.get(qb)
        def_col = def_idx_map.get(defense)

        if qb_col is None or def_col is None:
            continue

        # QB indicator
        rows.append(i)
        cols.append(qb_col)
        vals.append(1.0)

        # Defense indicator
        rows.append(i)
        cols.append(def_col)
        vals.append(1.0)

        # Home/away indicator (1 if QB's team is home, -1 if away)
        if include_home:
            is_home = 1.0 if posteam_arr[i] == home_arr[i] else -1.0
            rows.append(i)
            cols.append(n_qbs + n_defs)
            vals.append(is_home)

    X = sparse.csr_matrix(
        (vals, (rows, cols)),
        shape=(n_plays, n_cols),
    )

    return X, n_cols


def _get_play_target(plays: pd.DataFrame, weight_lookup: dict[str, float]) -> np.ndarray:
    """Compute the per-play wPV value using air-adjusted outcome buckets.

    Uses outcome_bucket_air if available (partial YAC stripped), else outcome_bucket.

    Args:
        plays: Play-level DataFrame.
        weight_lookup: Bucket -> normalized weight mapping.

    Returns:
        1D array of per-play wPV values.
    """
    # Prefer air-adjusted buckets (Tier 2 output) if available
    if DCOL.OUTCOME_BUCKET_AIR in plays.columns:
        bucket_col = DCOL.OUTCOME_BUCKET_AIR
    else:
        bucket_col = DCOL.OUTCOME_BUCKET

    return plays[bucket_col].map(weight_lookup).fillna(0.0).values


# ---------------------------------------------------------------------------
# Ridge regression opponent model
# ---------------------------------------------------------------------------

def fit_opponent_model_ridge(
    plays: pd.DataFrame,
    weight_lookup: dict[str, float],
    alpha: float = 100.0,
    min_plays_per_qb: int = 100,
    min_plays_per_defense: int = 200,
    include_home: bool = True,
) -> dict:
    """Fit the ridge regression opponent adjustment model for a single season.

    Model: outcome[play] = β_QB[qb] + β_DEF[def] + β_HOME * is_home + intercept

    Args:
        plays: Play-level DataFrame for a single season (passing plays only).
        weight_lookup: Bucket -> normalized weight mapping.
        alpha: Ridge regularization strength.
        min_plays_per_qb: Minimum plays to include a QB.
        min_plays_per_defense: Minimum plays to include a defense.
        include_home: Whether to include home/away indicator.

    Returns:
        Dict with keys: qb_ratings, def_ratings, home_advantage, intercept,
        model_diagnostics, qb_ids, def_ids.
    """
    df = plays.copy()

    # Only passing plays with valid passer
    df = df[df[COL.PASSER_PLAYER_ID].notna()].copy()

    # Filter to eligible QBs (min plays threshold)
    qb_counts = df[COL.PASSER_PLAYER_ID].value_counts()
    eligible_qbs = set(qb_counts[qb_counts >= min_plays_per_qb].index)
    df = df[df[COL.PASSER_PLAYER_ID].isin(eligible_qbs)]

    # Filter to eligible defenses (min plays threshold)
    def_counts = df[COL.DEFTEAM].value_counts()
    eligible_defs = set(def_counts[def_counts >= min_plays_per_defense].index)
    df = df[df[COL.DEFTEAM].isin(eligible_defs)]

    if len(df) == 0:
        logger.warning("No eligible plays after filtering — cannot fit opponent model")
        return {}

    qb_ids = sorted(eligible_qbs)
    def_ids = sorted(eligible_defs)

    logger.info(
        f"Fitting ridge opponent model: {len(df):,} plays, "
        f"{len(qb_ids)} QBs, {len(def_ids)} defenses, alpha={alpha}"
    )

    # Build design matrix and target
    y = _get_play_target(df, weight_lookup)
    X, n_cols = _build_design_matrix(df, qb_ids, def_ids, include_home)

    # Fit ridge regression
    model = Ridge(alpha=alpha, fit_intercept=True)
    model.fit(X, y)

    n_qbs = len(qb_ids)
    n_defs = len(def_ids)

    # Extract coefficients
    qb_coefs = model.coef_[:n_qbs]
    def_coefs = model.coef_[n_qbs:n_qbs + n_defs]
    home_advantage = model.coef_[-1] if include_home else 0.0
    intercept = model.intercept_

    qb_ratings = {qb: float(c) for qb, c in zip(qb_ids, qb_coefs)}
    def_ratings = {d: float(c) for d, c in zip(def_ids, def_coefs)}

    # R² on the training data
    y_pred = model.predict(X)
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

    diagnostics = {
        "alpha": alpha,
        "r_squared": round(r_squared, 4),
        "home_advantage": round(float(home_advantage), 6),
        "intercept": round(float(intercept), 6),
        "n_plays": len(df),
        "n_qbs": n_qbs,
        "n_defenses": n_defs,
        "qb_coef_sum": round(float(np.sum(qb_coefs)), 6),
        "def_coef_sum": round(float(np.sum(def_coefs)), 6),
    }

    logger.info(
        f"Ridge model fit: R²={r_squared:.4f}, "
        f"home_adv={home_advantage:.4f}, intercept={intercept:.4f}"
    )

    return {
        "qb_ratings": qb_ratings,
        "def_ratings": def_ratings,
        "home_advantage": float(home_advantage),
        "intercept": float(intercept),
        "diagnostics": diagnostics,
        "qb_ids": qb_ids,
        "def_ids": def_ids,
    }


# ---------------------------------------------------------------------------
# Iterative schedule adjustment (fallback)
# ---------------------------------------------------------------------------

def fit_opponent_model_iterative(
    plays: pd.DataFrame,
    weight_lookup: dict[str, float],
    min_plays_per_qb: int = 100,
    n_iterations: int = 20,
) -> dict:
    """Iterative simultaneous schedule adjustment (fallback method).

    For each iteration, adjust QB ratings by the average defense quality they faced,
    and defense ratings by the average QB quality they faced. Converges to the same
    fixed point as ridge but with less elegant regularization.

    Args:
        plays: Play-level DataFrame for a single season.
        weight_lookup: Bucket -> normalized weight mapping.
        min_plays_per_qb: Minimum plays to include a QB.
        n_iterations: Number of iterations (typically converges by 10-15).

    Returns:
        Dict with same schema as fit_opponent_model_ridge().
    """
    df = plays[plays[COL.PASSER_PLAYER_ID].notna()].copy()

    # Target values
    y = _get_play_target(df, weight_lookup)
    df["_wpv_value"] = y

    # Filter by min plays
    qb_counts = df[COL.PASSER_PLAYER_ID].value_counts()
    eligible_qbs = set(qb_counts[qb_counts >= min_plays_per_qb].index)
    df = df[df[COL.PASSER_PLAYER_ID].isin(eligible_qbs)]

    if len(df) == 0:
        return {}

    # Compute raw averages
    league_avg = df["_wpv_value"].mean()

    qb_raw = df.groupby(COL.PASSER_PLAYER_ID)["_wpv_value"].mean().to_dict()
    def_raw = df.groupby(COL.DEFTEAM)["_wpv_value"].mean().to_dict()

    adjusted_qb = dict(qb_raw)
    adjusted_def = dict(def_raw)

    for iteration in range(n_iterations):
        # Adjust QBs by average defense quality faced
        for qb in adjusted_qb:
            qb_plays = df[df[COL.PASSER_PLAYER_ID] == qb]
            defs_faced = qb_plays[COL.DEFTEAM].value_counts()
            avg_def = sum(
                adjusted_def.get(d, league_avg) * cnt
                for d, cnt in defs_faced.items()
            ) / len(qb_plays)
            if abs(avg_def) > 1e-10:
                adjusted_qb[qb] = qb_raw[qb] * (league_avg / avg_def)

        # Adjust defenses by average QB quality faced
        for defense in adjusted_def:
            def_plays = df[df[COL.DEFTEAM] == defense]
            qbs_faced = def_plays[COL.PASSER_PLAYER_ID].value_counts()
            avg_qb = sum(
                adjusted_qb.get(q, league_avg) * cnt
                for q, cnt in qbs_faced.items()
            ) / len(def_plays)
            if abs(avg_qb) > 1e-10:
                adjusted_def[defense] = def_raw[defense] * (league_avg / avg_qb)

    # Convert to same output format as ridge
    qb_ratings = {qb: val - league_avg for qb, val in adjusted_qb.items()}
    def_ratings = {d: val - league_avg for d, val in adjusted_def.items()}

    return {
        "qb_ratings": qb_ratings,
        "def_ratings": def_ratings,
        "home_advantage": 0.0,
        "intercept": league_avg,
        "diagnostics": {
            "method": "iterative",
            "n_iterations": n_iterations,
            "n_plays": len(df),
            "n_qbs": len(qb_ratings),
            "n_defenses": len(def_ratings),
        },
        "qb_ids": sorted(qb_ratings.keys()),
        "def_ids": sorted(def_ratings.keys()),
    }


# ---------------------------------------------------------------------------
# Adjusted cQB conversion
# ---------------------------------------------------------------------------

def compute_adjusted_cqb(
    model_result: dict,
    cqb_leaderboard: pd.DataFrame,
    cpoe_weight: float = 0.15,
) -> pd.DataFrame:
    """Convert ridge QB coefficients into adjusted cQB on the 100 index scale.

    The ridge β_QB captures outcome-based passing value (wPV_partial_yac).
    We add back the CPOE bonus (which is already somewhat opponent-independent)
    and rescale to the 100 = league average index.

    Args:
        model_result: Output from fit_opponent_model_ridge().
        cqb_leaderboard: Tier 2 cQB leaderboard with player_id, cqb, mean_cpoe,
                         cqb_raw, wpv_air_adjusted columns.
        cpoe_weight: Weight for CPOE bonus (from cqb config).

    Returns:
        DataFrame with adjusted_cqb and decomposition columns.
    """
    if not model_result or "qb_ratings" not in model_result:
        return pd.DataFrame()

    qb_ratings = model_result["qb_ratings"]
    intercept = model_result.get("intercept", 0.0)

    # Build QB rating DataFrame
    rows = []
    for qb_id, beta_qb in qb_ratings.items():
        rows.append({"player_id": qb_id, "beta_qb": beta_qb})

    if not rows:
        return pd.DataFrame()

    adj_df = pd.DataFrame(rows)

    # Merge with cQB leaderboard for CPOE and name info
    merge_cols = ["player_id"]
    if "player_name" in cqb_leaderboard.columns:
        merge_cols.append("player_name")
    if "mean_cpoe" in cqb_leaderboard.columns:
        merge_cols.append("mean_cpoe")
    if "total_plays" in cqb_leaderboard.columns:
        merge_cols.append("total_plays")
    if "cqb" in cqb_leaderboard.columns:
        merge_cols.append("cqb")
    if "wpv_air_adjusted" in cqb_leaderboard.columns:
        merge_cols.append("wpv_air_adjusted")

    available_cols = [c for c in merge_cols if c in cqb_leaderboard.columns]
    adj_df = adj_df.merge(
        cqb_leaderboard[available_cols],
        on="player_id",
        how="inner",
    )

    if len(adj_df) == 0:
        return pd.DataFrame()

    # Add CPOE bonus back to the opponent-adjusted rating
    adj_df["mean_cpoe"] = adj_df["mean_cpoe"].fillna(0.0)
    adj_df["cpoe_bonus"] = adj_df["mean_cpoe"] * cpoe_weight
    adj_df["adjusted_cqb_raw"] = adj_df["beta_qb"] + adj_df["cpoe_bonus"] + intercept

    # Scale to index (100 = league average)
    league_avg = adj_df["adjusted_cqb_raw"].mean()
    if abs(league_avg) < 1e-10:
        adj_df["adjusted_cqb"] = 100.0
    else:
        adj_df["adjusted_cqb"] = (adj_df["adjusted_cqb_raw"] / league_avg) * 100.0

    # Compute adjustment delta (how much opponent adjustment changed the cQB)
    if "cqb" in adj_df.columns:
        adj_df["adjustment_delta"] = adj_df["adjusted_cqb"] - adj_df["cqb"]
    else:
        adj_df["adjustment_delta"] = 0.0

    # Rename raw cQB to raw_cqb for clarity
    if "cqb" in adj_df.columns:
        adj_df = adj_df.rename(columns={"cqb": "raw_cqb"})

    return adj_df.sort_values("adjusted_cqb", ascending=False).reset_index(drop=True)


def compute_avg_defense_faced(
    plays: pd.DataFrame,
    def_ratings: dict[str, float],
    min_plays_per_qb: int = 100,
) -> pd.DataFrame:
    """Compute the average defense rating faced by each QB.

    Args:
        plays: Play-level DataFrame for a single season.
        def_ratings: Defense -> rating mapping from opponent model.
        min_plays_per_qb: Minimum plays for inclusion.

    Returns:
        DataFrame with player_id and defenses_faced_avg_rating.
    """
    df = plays[plays[COL.PASSER_PLAYER_ID].notna()].copy()
    df["_def_rating"] = df[COL.DEFTEAM].map(def_ratings).fillna(0.0)

    agg = df.groupby(COL.PASSER_PLAYER_ID).agg(
        defenses_faced_avg_rating=("_def_rating", "mean"),
        n_plays=(COL.PASSER_PLAYER_ID, "size"),
    ).reset_index().rename(columns={COL.PASSER_PLAYER_ID: "player_id"})

    return agg[agg["n_plays"] >= min_plays_per_qb][
        ["player_id", "defenses_faced_avg_rating"]
    ]


# ---------------------------------------------------------------------------
# Output / export helpers
# ---------------------------------------------------------------------------

def save_opponent_adjusted_qbs(
    adj_df: pd.DataFrame,
    def_faced: pd.DataFrame,
    season: int,
) -> Path:
    """Save opponent-adjusted QB ratings to CSV.

    Args:
        adj_df: Adjusted cQB DataFrame from compute_adjusted_cqb().
        def_faced: Average defense strength faced from compute_avg_defense_faced().
        season: Season year.

    Returns:
        Path to the saved CSV.
    """
    from src.utils.io import write_csv

    root = project_root()
    out = adj_df.copy()

    if len(def_faced) > 0:
        out = out.merge(def_faced, on="player_id", how="left")

    out["season"] = season

    cols = [
        "player_id", "player_name", "season", "raw_cqb", "adjusted_cqb",
        "adjustment_delta", "defenses_faced_avg_rating",
    ]
    available = [c for c in cols if c in out.columns]
    out = out[available].sort_values("adjusted_cqb", ascending=False)

    path = root / "output" / "metrics" / f"opponent_adjusted_{season}.csv"
    write_csv(out, path)
    logger.info(f"Opponent-adjusted QBs saved: {path}")
    return path


def save_defense_ratings(
    def_ratings: dict[str, float],
    plays: pd.DataFrame,
    season: int,
) -> Path:
    """Save per-season defense pass defense ratings to CSV.

    Args:
        def_ratings: Defense -> rating mapping.
        plays: Play-level DataFrame for computing play counts.
        season: Season year.

    Returns:
        Path to the saved CSV.
    """
    from src.utils.io import write_csv

    root = project_root()

    # Count plays against each defense
    def_plays = (
        plays[plays[COL.PASSER_PLAYER_ID].notna()]
        .groupby(COL.DEFTEAM)
        .size()
        .reset_index(name="plays_against")
        .rename(columns={COL.DEFTEAM: "team"})
    )

    rows = []
    for team, rating in def_ratings.items():
        pa = def_plays.loc[def_plays["team"] == team, "plays_against"]
        pa_val = int(pa.iloc[0]) if len(pa) > 0 else 0
        rows.append({
            "team": team,
            "season": season,
            "pass_def_rating": round(rating, 6),
            "plays_against": pa_val,
        })

    df = pd.DataFrame(rows).sort_values("pass_def_rating", ascending=True)
    path = root / "output" / "metrics" / f"defense_ratings_{season}.csv"
    write_csv(df, path)
    logger.info(f"Defense ratings saved: {path}")
    return path


def save_model_diagnostics(diagnostics: dict, season: int) -> Path:
    """Save model diagnostics to JSON.

    Args:
        diagnostics: Model diagnostic dict.
        season: Season year.

    Returns:
        Path to the saved JSON.
    """
    root = project_root()
    path = root / "output" / "models" / f"opponent_model_{season}.json"
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w") as f:
        json.dump(diagnostics, f, indent=2)

    logger.info(f"Opponent model diagnostics saved: {path}")
    return path


# ---------------------------------------------------------------------------
# Defense leaderboard (bonus output)
# ---------------------------------------------------------------------------

def build_defense_leaderboard(
    def_ratings: dict[str, float],
    plays: pd.DataFrame,
    cqb_leaderboard: pd.DataFrame,
    season: int,
) -> pd.DataFrame:
    """Build a defense leaderboard with pass defense ratings.

    Args:
        def_ratings: Defense -> rating mapping.
        plays: Play-level DataFrame for the season.
        cqb_leaderboard: cQB leaderboard for computing avg opposing QB cQB.
        season: Season year.

    Returns:
        DataFrame with team, season, pass_def_rating, pass_def_rank,
        plays_against, avg_opposing_qb_cqb.
    """
    df = plays[plays[COL.PASSER_PLAYER_ID].notna()].copy()

    # Build cQB lookup
    cqb_lookup = {}
    if "player_id" in cqb_leaderboard.columns and "cqb" in cqb_leaderboard.columns:
        cqb_lookup = dict(zip(cqb_leaderboard["player_id"], cqb_leaderboard["cqb"]))

    rows = []
    for team, rating in def_ratings.items():
        team_plays = df[df[COL.DEFTEAM] == team]
        n_plays = len(team_plays)

        # Average opposing QB cQB
        if cqb_lookup:
            team_plays_with_cqb = team_plays[COL.PASSER_PLAYER_ID].map(cqb_lookup)
            avg_opp_cqb = team_plays_with_cqb.mean()
        else:
            avg_opp_cqb = np.nan

        rows.append({
            "team": team,
            "season": season,
            "pass_def_rating": round(rating, 6),
            "plays_against": n_plays,
            "avg_opposing_qb_cqb": round(avg_opp_cqb, 1) if not np.isnan(avg_opp_cqb) else np.nan,
        })

    result = pd.DataFrame(rows)
    result = result.sort_values("pass_def_rating", ascending=True).reset_index(drop=True)
    result["pass_def_rank"] = result.index + 1

    return result
