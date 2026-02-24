"""Compute per-player wPV and wPV+ from calibrated weights."""

from __future__ import annotations

import pandas as pd
import numpy as np

from src.data.schema import COL, DCOL
from src.utils.config import WeightsConfig, PipelineConfig
from src.utils.constants import PASSING_BUCKETS, RUSHING_BUCKETS, OutcomeBucket
from src.tier1.normalize import compute_wpv_plus


def _build_weight_lookup(weight_table: pd.DataFrame) -> dict[str, float]:
    """Build a bucket→weight mapping from the weight table.

    Args:
        weight_table: DataFrame with 'bucket' and 'weight_normalized' columns.

    Returns:
        Dictionary mapping bucket name to normalized weight.
    """
    return dict(zip(weight_table["bucket"], weight_table["weight_normalized"]))


def compute_player_wpv(
    plays: pd.DataFrame,
    weight_lookup: dict[str, float],
    player_col: str,
    bucket_filter: set[str] | None = None,
) -> pd.DataFrame:
    """Compute wPV for each player.

    wPV = sum(weight_i * count_i) / total_opportunities

    Args:
        plays: Play-level DataFrame with outcome_bucket.
        weight_lookup: Bucket→weight mapping.
        player_col: Column identifying the player (passer_id or rusher_id).
        bucket_filter: If provided, only consider plays in these buckets.

    Returns:
        DataFrame with player_id, player_name, total_plays, weighted_sum, wpv.
    """
    df = plays.copy()

    # Filter to relevant plays
    df = df[df[player_col].notna()]
    if bucket_filter:
        bucket_strs = {b.value if isinstance(b, OutcomeBucket) else b for b in bucket_filter}
        df = df[df[DCOL.OUTCOME_BUCKET].isin(bucket_strs)]

    # Map each play to its weight
    df["play_weight"] = df[DCOL.OUTCOME_BUCKET].map(weight_lookup).fillna(0.0)

    # Resolve name column
    if player_col == COL.PASSER_PLAYER_ID:
        name_col = COL.PASSER_PLAYER_NAME
    elif player_col == COL.RUSHER_PLAYER_ID:
        name_col = COL.RUSHER_PLAYER_NAME
    else:
        name_col = player_col

    # Aggregate per player
    agg = df.groupby(player_col).agg(
        player_name=(name_col, "first"),
        total_plays=(DCOL.OUTCOME_BUCKET, "count"),
        weighted_sum=("play_weight", "sum"),
    ).reset_index()

    agg = agg.rename(columns={player_col: "player_id"})
    agg["wpv"] = agg["weighted_sum"] / agg["total_plays"]

    return agg


def compute_wpv_pass(
    plays: pd.DataFrame,
    weight_lookup: dict[str, float],
    pipeline_cfg: PipelineConfig,
) -> pd.DataFrame:
    """Compute wPV_pass and wPV+_pass for all qualifying passers.

    Args:
        plays: Filtered play-level DataFrame.
        weight_lookup: Bucket→weight mapping.
        pipeline_cfg: Pipeline config with minimum dropback threshold.

    Returns:
        Player-level DataFrame with wpv_pass, wpv_plus columns.
    """
    agg = compute_player_wpv(
        plays, weight_lookup, COL.PASSER_PLAYER_ID, PASSING_BUCKETS
    )

    # Filter by minimum dropbacks
    min_db = pipeline_cfg.filters.minimum_dropbacks
    agg = agg[agg["total_plays"] >= min_db].copy()

    # Compute league average wPV for passing
    if len(agg) > 0:
        # Weight by plays for a proper league average
        league_avg = (
            (agg["wpv"] * agg["total_plays"]).sum() / agg["total_plays"].sum()
        )
    else:
        league_avg = 0.320

    agg["wpv_plus"] = agg["wpv"].apply(lambda x: compute_wpv_plus(x, league_avg))
    agg["league_avg_wpv"] = league_avg

    agg = agg.rename(columns={
        "wpv": "wpv_pass",
        "wpv_plus": "wpv_pass_plus",
    })

    return agg.sort_values("wpv_pass_plus", ascending=False).reset_index(drop=True)


def compute_wpv_rush(
    plays: pd.DataFrame,
    weight_lookup: dict[str, float],
    pipeline_cfg: PipelineConfig,
) -> pd.DataFrame:
    """Compute wPV_rush and wPV+_rush for all qualifying rushers.

    Args:
        plays: Filtered play-level DataFrame.
        weight_lookup: Bucket→weight mapping.
        pipeline_cfg: Pipeline config with minimum carry threshold.

    Returns:
        Player-level DataFrame with wpv_rush, wpv_plus columns.
    """
    agg = compute_player_wpv(
        plays, weight_lookup, COL.RUSHER_PLAYER_ID, RUSHING_BUCKETS
    )

    # Filter by minimum carries
    min_carries = pipeline_cfg.filters.minimum_carries
    agg = agg[agg["total_plays"] >= min_carries].copy()

    # Compute league average wPV for rushing
    if len(agg) > 0:
        league_avg = (
            (agg["wpv"] * agg["total_plays"]).sum() / agg["total_plays"].sum()
        )
    else:
        league_avg = 0.320

    agg["wpv_plus"] = agg["wpv"].apply(lambda x: compute_wpv_plus(x, league_avg))
    agg["league_avg_wpv"] = league_avg

    agg = agg.rename(columns={
        "wpv": "wpv_rush",
        "wpv_plus": "wpv_rush_plus",
    })

    return agg.sort_values("wpv_rush_plus", ascending=False).reset_index(drop=True)


def compute_all_wpv(
    plays: pd.DataFrame,
    weight_table: pd.DataFrame,
    pipeline_cfg: PipelineConfig,
    season: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute both passing and rushing wPV leaderboards.

    Args:
        plays: Feature-engineered, filtered play DataFrame.
        weight_table: Calibrated and normalized weight table.
        pipeline_cfg: Pipeline configuration.
        season: If provided, filter to this season only.

    Returns:
        Tuple of (passing_leaderboard, rushing_leaderboard).
    """
    weight_lookup = _build_weight_lookup(weight_table)

    df = plays.copy()
    if season is not None:
        df = df[df[COL.SEASON] == season]

    pass_lb = compute_wpv_pass(df, weight_lookup, pipeline_cfg)
    rush_lb = compute_wpv_rush(df, weight_lookup, pipeline_cfg)

    if season is not None:
        pass_lb["season"] = season
        rush_lb["season"] = season

    return pass_lb, rush_lb
