"""Normalize raw weights to a wOBA-like scale and compute wPV+."""

from __future__ import annotations

import pandas as pd
import numpy as np

from src.data.schema import DCOL
from src.utils.config import WeightsConfig


def normalize_weights(
    weight_table: pd.DataFrame,
    play_df: pd.DataFrame,
    config: WeightsConfig,
) -> pd.DataFrame:
    """Normalize raw weights so league-mean wPV equals the target (e.g., 0.320).

    The scale factor is: target_mean / league_avg_raw_wPV.
    League avg raw wPV is computed by weighting each bucket's raw weight
    by its frequency in the dataset.

    Args:
        weight_table: DataFrame with 'bucket' and 'weight_raw' columns.
        play_df: The play-level DataFrame (to compute bucket frequencies).
        config: Weights config with normalization target.

    Returns:
        weight_table with added 'weight_normalized' column.
    """
    target = config.normalization.target_mean

    # Compute bucket frequencies from the play data
    bucket_counts = play_df[DCOL.OUTCOME_BUCKET].value_counts()
    total_plays = bucket_counts.sum()

    # Compute league average raw wPV (frequency-weighted mean of bucket weights)
    league_avg_raw = 0.0
    for _, row in weight_table.iterrows():
        bucket = row["bucket"]
        freq = bucket_counts.get(bucket, 0) / total_plays
        league_avg_raw += row["weight_raw"] * freq

    if abs(league_avg_raw) < 1e-10:
        # Avoid division by zero
        scale_factor = 1.0
    else:
        scale_factor = target / league_avg_raw

    weight_table = weight_table.copy()
    weight_table["weight_normalized"] = weight_table["weight_raw"] * scale_factor
    weight_table["scale_factor"] = scale_factor

    print(f"Normalization: league_avg_raw={league_avg_raw:.4f}, "
          f"scale_factor={scale_factor:.4f}, target={target}")

    return weight_table


def compute_wpv_plus(player_wpv: float, league_avg_wpv: float) -> float:
    """Compute wPV+ index: (player_wPV / league_avg_wPV) * 100.

    Args:
        player_wpv: The player's wPV rate.
        league_avg_wpv: The league average wPV rate.

    Returns:
        wPV+ value where 100 = league average.
    """
    if abs(league_avg_wpv) < 1e-10:
        return 100.0
    return (player_wpv / league_avg_wpv) * 100.0
