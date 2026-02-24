"""Next-score weight derivation engine (Section 7 of the design doc).

For each play, look forward along the drive to find the next scoring event.
Compute the average next-score value for each outcome_bucket. This is the
empirical weight. Pool across all seasons in the calibration window.
"""

from __future__ import annotations

import pandas as pd
import numpy as np

from src.data.schema import COL, DCOL
from src.utils.config import WeightsConfig, project_root
from src.utils.constants import NEXT_SCORE_VALUES
from src.utils.io import write_parquet, write_csv


def _assign_next_score_value(df: pd.DataFrame) -> pd.DataFrame:
    """For each play, assign the point value of the next scoring event.

    Uses the fixed_drive_result field from nflverse which records the
    outcome of each drive (Touchdown, Field goal, Opp touchdown, Safety, etc.).
    We map these to point values from the perspective of the offensive team.

    Args:
        df: PBP DataFrame with drive result info.

    Returns:
        DataFrame with next_score_value column added.
    """
    df = df.copy()

    # Map drive results to point values
    drive_result_map = {
        "Touchdown": NEXT_SCORE_VALUES["offensive_td"],
        "Field goal": NEXT_SCORE_VALUES["field_goal"],
        "Opp touchdown": NEXT_SCORE_VALUES["defensive_td"],
        "Safety": NEXT_SCORE_VALUES["safety"],
        # All other outcomes (punt, turnover, end of half, etc.) = 0
    }

    df[DCOL.NEXT_SCORE_VALUE] = (
        df[COL.FIXED_DRIVE_RESULT]
        .map(drive_result_map)
        .fillna(NEXT_SCORE_VALUES["no_score"])
    )

    return df


def calibrate_weights(df: pd.DataFrame, config: WeightsConfig) -> pd.DataFrame:
    """Derive empirical weights for each outcome bucket using next-score method.

    For each outcome_bucket, compute the mean next-score value across all
    plays in that bucket, pooled across the calibration window.

    Args:
        df: Feature-engineered PBP DataFrame with outcome_bucket column.
        config: Weights configuration.

    Returns:
        DataFrame with columns: bucket, weight_raw, std, n_plays.
    """
    # Filter to calibration seasons
    cal_seasons = config.calibration.calibration_seasons
    cal_df = df[df[COL.SEASON].isin(cal_seasons)].copy()
    print(f"Calibrating weights on {len(cal_df):,} plays from {len(cal_seasons)} seasons")

    # Assign next-score values
    cal_df = _assign_next_score_value(cal_df)

    # Compute per-bucket statistics
    grouped = cal_df.groupby(DCOL.OUTCOME_BUCKET)[DCOL.NEXT_SCORE_VALUE]
    weight_table = pd.DataFrame({
        "bucket": grouped.mean().index,
        "weight_raw": grouped.mean().values,
        "std": grouped.std().values,
        "n_plays": grouped.count().values,
    })

    # Flag buckets with insufficient samples
    min_n = config.calibration.min_bucket_sample
    weight_table["sufficient_sample"] = weight_table["n_plays"] >= min_n

    # Sort by weight descending
    weight_table = weight_table.sort_values("weight_raw", ascending=False).reset_index(drop=True)

    print("\nCalibrated weight table:")
    for _, row in weight_table.iterrows():
        flag = "" if row["sufficient_sample"] else " [LOW SAMPLE]"
        print(f"  {row['bucket']:20s}  weight={row['weight_raw']:+.4f}  "
              f"n={int(row['n_plays']):>7,}{flag}")

    return weight_table


def save_weight_table(
    weight_table: pd.DataFrame,
    config: WeightsConfig,
    label: str = "calibrated",
) -> None:
    """Save the weight table to output/weights/.

    Args:
        weight_table: DataFrame with bucket weights.
        config: Weights config with output path.
        label: Label for the output file name.
    """
    root = project_root()
    out_dir = root / config.weights_dir

    csv_path = out_dir / f"weights_{label}.csv"
    parquet_path = out_dir / f"weights_{label}.parquet"

    write_csv(weight_table, csv_path)
    write_parquet(weight_table, parquet_path)
    print(f"Weight table saved → {csv_path}")
