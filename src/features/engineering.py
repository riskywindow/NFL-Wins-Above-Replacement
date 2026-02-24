"""Compute derived columns from Section 6.3 of the design doc."""

from __future__ import annotations

import pandas as pd

from src.data.schema import COL, DCOL
from src.utils.config import PipelineConfig
from src.utils.constants import PassDepth, PassDirection


def add_is_garbage_time(df: pd.DataFrame, cfg: PipelineConfig) -> pd.DataFrame:
    """Flag plays in garbage time based on win probability thresholds.

    Args:
        df: DataFrame with WP column.
        cfg: Pipeline config containing garbage time WP bounds.

    Returns:
        DataFrame with is_garbage_time column.
    """
    lower = cfg.filters.garbage_time_wp_lower
    upper = cfg.filters.garbage_time_wp_upper
    df[DCOL.IS_GARBAGE_TIME] = (
        (df[COL.WP] < lower) | (df[COL.WP] > upper)
    ).astype(int)
    return df


def add_is_screen(df: pd.DataFrame) -> pd.DataFrame:
    """Flag screen passes (air_yards <= 0 and complete_pass == 1).

    Args:
        df: DataFrame with air_yards and complete_pass columns.

    Returns:
        DataFrame with is_screen column.
    """
    df[DCOL.IS_SCREEN] = (
        (df[COL.AIR_YARDS].fillna(1) <= 0) & (df[COL.COMPLETE_PASS] == 1)
    ).astype(int)
    return df


def add_under_pressure(df: pd.DataFrame) -> pd.DataFrame:
    """Flag plays where QB was under pressure (qb_hit or sack).

    Args:
        df: DataFrame with qb_hit and sack columns.

    Returns:
        DataFrame with under_pressure column.
    """
    df[DCOL.UNDER_PRESSURE] = (
        (df[COL.QB_HIT] == 1) | (df[COL.SACK] == 1)
    ).astype(int)
    return df


def add_pass_depth_bucket(df: pd.DataFrame) -> pd.DataFrame:
    """Categorize pass depth into behind/short/medium/deep.

    Args:
        df: DataFrame with air_yards column.

    Returns:
        DataFrame with pass_depth_bucket column.
    """
    conditions = [
        df[COL.AIR_YARDS] < 0,
        df[COL.AIR_YARDS] <= 5,
        df[COL.AIR_YARDS] <= 15,
        df[COL.AIR_YARDS] > 15,
    ]
    choices = [
        PassDepth.BEHIND,
        PassDepth.SHORT,
        PassDepth.MEDIUM,
        PassDepth.DEEP,
    ]
    df[DCOL.PASS_DEPTH_BUCKET] = pd.Series(
        pd.Categorical(
            pd.cut(
                df[COL.AIR_YARDS],
                bins=[-float("inf"), -0.001, 5, 15, float("inf")],
                labels=[PassDepth.BEHIND, PassDepth.SHORT, PassDepth.MEDIUM, PassDepth.DEEP],
            )
        ),
        index=df.index,
    )
    return df


def add_air_yards_value(df: pd.DataFrame) -> pd.DataFrame:
    """Compute air-yards-only value (yards_gained minus yards_after_catch).

    Args:
        df: DataFrame with yards_gained and yards_after_catch columns.

    Returns:
        DataFrame with air_yards_value column.
    """
    df[DCOL.AIR_YARDS_VALUE] = df[COL.YARDS_GAINED] - df[COL.YARDS_AFTER_CATCH].fillna(0)
    return df


def add_season_half(df: pd.DataFrame) -> pd.DataFrame:
    """Tag plays as season half 1 (weeks 1-9) or half 2 (weeks 10+).

    Args:
        df: DataFrame with week column.

    Returns:
        DataFrame with season_half column.
    """
    df[DCOL.SEASON_HALF] = (df[COL.WEEK] > 9).astype(int) + 1
    return df


def add_opponent_id(df: pd.DataFrame) -> pd.DataFrame:
    """Set opponent_id to the defensive team.

    Args:
        df: DataFrame with defteam column.

    Returns:
        DataFrame with opponent_id column.
    """
    df[DCOL.OPPONENT_ID] = df[COL.DEFTEAM]
    return df


def fix_scramble_attribution(df: pd.DataFrame) -> pd.DataFrame:
    """For scramble plays, copy rusher IDs to passer IDs for QB attribution.

    nflverse tags scrambles as play_type='run' with rusher_player_id set
    but passer_player_id null. Since scrambles are QB plays, we copy the
    rusher info to passer fields so wPV_pass captures them.

    Args:
        df: DataFrame with qb_scramble, rusher/passer ID columns.

    Returns:
        DataFrame with passer IDs filled in for scrambles.
    """
    scramble_mask = df[COL.QB_SCRAMBLE] == 1
    df.loc[scramble_mask & df[COL.PASSER_PLAYER_ID].isna(), COL.PASSER_PLAYER_ID] = (
        df.loc[scramble_mask & df[COL.PASSER_PLAYER_ID].isna(), COL.RUSHER_PLAYER_ID]
    )
    df.loc[scramble_mask & df[COL.PASSER_PLAYER_NAME].isna(), COL.PASSER_PLAYER_NAME] = (
        df.loc[scramble_mask & df[COL.PASSER_PLAYER_NAME].isna(), COL.RUSHER_PLAYER_NAME]
    )
    n_fixed = scramble_mask.sum()
    print(f"Scramble attribution: {n_fixed:,} scramble plays attributed to passer")
    return df


def engineer_features(df: pd.DataFrame, pipeline_cfg: PipelineConfig) -> pd.DataFrame:
    """Run all feature engineering steps.

    Args:
        df: Cleaned PBP DataFrame (with outcome_bucket already assigned).
        pipeline_cfg: Pipeline configuration.

    Returns:
        DataFrame with all derived columns added.
    """
    df = df.copy()
    df = fix_scramble_attribution(df)
    df = add_is_garbage_time(df, pipeline_cfg)
    df = add_is_screen(df)
    df = add_under_pressure(df)
    df = add_pass_depth_bucket(df)
    df = add_air_yards_value(df)
    df = add_season_half(df)
    df = add_opponent_id(df)

    gt_count = df[DCOL.IS_GARBAGE_TIME].sum()
    print(f"Feature engineering complete: {gt_count:,} garbage-time plays flagged")
    return df
