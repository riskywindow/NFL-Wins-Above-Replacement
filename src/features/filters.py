"""Configurable play filters driven by pipeline_config.yaml."""

from __future__ import annotations

import pandas as pd

from src.data.schema import COL, DCOL
from src.utils.config import PipelineConfig


def filter_garbage_time(df: pd.DataFrame, cfg: PipelineConfig) -> pd.DataFrame:
    """Remove garbage-time plays if configured.

    Args:
        df: DataFrame with is_garbage_time column.
        cfg: Pipeline config with garbage time settings.

    Returns:
        Filtered DataFrame.
    """
    if cfg.filters.exclude_garbage_time:
        before = len(df)
        df = df[df[DCOL.IS_GARBAGE_TIME] == 0].copy()
        print(f"Garbage time filter: {before:,} → {len(df):,} plays")
    return df


def filter_minimum_dropbacks(
    df: pd.DataFrame, min_dropbacks: int, player_col: str = COL.PASSER_PLAYER_ID
) -> pd.DataFrame:
    """Filter to players meeting minimum dropback threshold.

    Args:
        df: Player-aggregated DataFrame with a count column or raw play data.
        min_dropbacks: Minimum number of plays for inclusion.
        player_col: Column identifying the player.

    Returns:
        Filtered DataFrame including only qualifying players.
    """
    counts = df.groupby(player_col).size()
    qualifying = counts[counts >= min_dropbacks].index
    return df[df[player_col].isin(qualifying)].copy()


def filter_minimum_carries(
    df: pd.DataFrame, min_carries: int, player_col: str = COL.RUSHER_PLAYER_ID
) -> pd.DataFrame:
    """Filter to rushers meeting minimum carry threshold.

    Args:
        df: Play-level DataFrame.
        min_carries: Minimum carries for inclusion.
        player_col: Column identifying the rusher.

    Returns:
        Filtered DataFrame.
    """
    counts = df.groupby(player_col).size()
    qualifying = counts[counts >= min_carries].index
    return df[df[player_col].isin(qualifying)].copy()


def apply_metric_filters(df: pd.DataFrame, cfg: PipelineConfig) -> pd.DataFrame:
    """Apply all configurable filters for metric computation.

    This filters garbage time plays for metric computation. It does NOT
    filter for weight calibration (calibration uses all plays including
    garbage time, as the weights represent average outcomes across all contexts).

    Args:
        df: Feature-engineered DataFrame.
        cfg: Pipeline configuration.

    Returns:
        Filtered DataFrame ready for metric computation.
    """
    df = filter_garbage_time(df, cfg)
    return df
