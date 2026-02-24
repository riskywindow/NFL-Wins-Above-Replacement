"""Cleaning pipeline: drop non-plays, filter to offensive plays, cast types, handle nulls."""

from __future__ import annotations

import pandas as pd

from src.data.schema import COL, DCOL, EXPECTED_DTYPES
from src.utils.config import PipelineConfig, project_root, DataConfig
from src.utils.io import write_parquet


def drop_non_plays(df: pd.DataFrame) -> pd.DataFrame:
    """Remove rows that aren't real plays (nulls, timeouts, etc.)."""
    return df.dropna(subset=[COL.PLAY_TYPE]).copy()


def filter_offensive_plays(df: pd.DataFrame, play_types: list[str]) -> pd.DataFrame:
    """Keep only offensive play types (pass, run). Scrambles are included under pass."""
    return df[df[COL.PLAY_TYPE].isin(play_types)].copy()


def drop_no_player(df: pd.DataFrame) -> pd.DataFrame:
    """Drop plays where both passer and rusher IDs are null."""
    mask = df[COL.PASSER_PLAYER_ID].notna() | df[COL.RUSHER_PLAYER_ID].notna()
    return df[mask].copy()


def remove_kneels_and_spikes(df: pd.DataFrame, pipeline_cfg: PipelineConfig) -> pd.DataFrame:
    """Remove kneel-downs and spikes if configured."""
    mask = pd.Series(True, index=df.index)
    if pipeline_cfg.filters.exclude_kneel_downs and COL.QB_KNEEL in df.columns:
        mask = mask & (df[COL.QB_KNEEL] != 1)
    if pipeline_cfg.filters.exclude_spikes and COL.QB_SPIKE in df.columns:
        mask = mask & (df[COL.QB_SPIKE] != 1)
    return df[mask].copy()


def cast_types(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure key columns have the correct dtypes."""
    for col_name, dtype in EXPECTED_DTYPES.items():
        if col_name in df.columns:
            df[col_name] = pd.to_numeric(df[col_name], errors="coerce")
    return df


def handle_nulls(df: pd.DataFrame) -> pd.DataFrame:
    """Handle known null patterns in the PBP data.

    - air_yards: null on run plays (expected, leave as NaN)
    - pass_location: null on ~5% of passes — impute as 'middle'
    - yards_after_catch: null on incompletions/runs (expected, fill with 0)
    - fumble_lost: fill NaN with 0
    """
    if COL.PASS_LOCATION in df.columns:
        pass_mask = df[COL.PLAY_TYPE] == "pass"
        df.loc[pass_mask & df[COL.PASS_LOCATION].isna(), COL.PASS_LOCATION] = "middle"

    if COL.YARDS_AFTER_CATCH in df.columns:
        df[COL.YARDS_AFTER_CATCH] = df[COL.YARDS_AFTER_CATCH].fillna(0.0)

    if COL.FUMBLE_LOST in df.columns:
        df[COL.FUMBLE_LOST] = df[COL.FUMBLE_LOST].fillna(0.0)

    if COL.QB_HIT in df.columns:
        df[COL.QB_HIT] = df[COL.QB_HIT].fillna(0.0)

    if COL.SACK in df.columns:
        df[COL.SACK] = df[COL.SACK].fillna(0.0)

    if COL.INTERCEPTION in df.columns:
        df[COL.INTERCEPTION] = df[COL.INTERCEPTION].fillna(0.0)

    if COL.COMPLETE_PASS in df.columns:
        df[COL.COMPLETE_PASS] = df[COL.COMPLETE_PASS].fillna(0.0)

    if COL.TOUCHDOWN in df.columns:
        df[COL.TOUCHDOWN] = df[COL.TOUCHDOWN].fillna(0.0)

    if COL.QB_SCRAMBLE in df.columns:
        df[COL.QB_SCRAMBLE] = df[COL.QB_SCRAMBLE].fillna(0.0)

    return df


def clean(df: pd.DataFrame, pipeline_cfg: PipelineConfig) -> pd.DataFrame:
    """Run the full cleaning pipeline.

    Args:
        df: Raw PBP DataFrame.
        pipeline_cfg: Pipeline configuration with filters and play types.

    Returns:
        Cleaned DataFrame ready for feature engineering.
    """
    n_start = len(df)
    df = drop_non_plays(df)
    df = filter_offensive_plays(df, pipeline_cfg.play_types_offensive)
    df = drop_no_player(df)
    df = remove_kneels_and_spikes(df, pipeline_cfg)
    df = cast_types(df)
    df = handle_nulls(df)
    n_end = len(df)
    print(f"Cleaning: {n_start:,} → {n_end:,} plays ({n_start - n_end:,} removed)")
    return df


def clean_and_save(
    df: pd.DataFrame,
    pipeline_cfg: PipelineConfig,
    data_cfg: DataConfig,
) -> pd.DataFrame:
    """Clean data and save per-season parquet files to processed_dir.

    Args:
        df: Raw PBP DataFrame.
        pipeline_cfg: Pipeline configuration.
        data_cfg: Data configuration with processed_dir.

    Returns:
        Cleaned DataFrame.
    """
    cleaned = clean(df, pipeline_cfg)
    root = project_root()
    for season in cleaned[COL.SEASON].unique():
        season_df = cleaned[cleaned[COL.SEASON] == season]
        path = root / data_cfg.processed_dir / f"plays_{season}.parquet"
        write_parquet(season_df, path)
        print(f"  Saved {len(season_df):,} cleaned plays → {path}")
    return cleaned
