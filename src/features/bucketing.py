"""Play classification — assign every play an outcome_bucket tag.

Implements the classify_play() function from Section 6.2 of the design doc.
"""

from __future__ import annotations

import pandas as pd

from src.data.schema import COL, DCOL
from src.utils.config import BucketConfig
from src.utils.constants import OutcomeBucket, PlayType


def _is_throwaway(
    air_yards: float | None,
    pass_location: str | None,
    yards_gained: float | None,
) -> bool:
    """Detect intentional throwaways using the heuristic from the design doc.

    A pass is a throwaway if air_yards <= 0, pass_location is sideline
    (left or right), and yards_gained == 0.
    """
    if air_yards is None or pd.isna(air_yards):
        return False
    if air_yards > 0:
        return False
    if pass_location not in ("left", "right"):
        return False
    if yards_gained is None or pd.isna(yards_gained):
        return False
    return yards_gained == 0


def classify_play(row: pd.Series, bucket_cfg: BucketConfig) -> str:
    """Classify a single play into an OutcomeBucket.

    Args:
        row: A single row from the PBP DataFrame.
        bucket_cfg: Bucket boundary configuration.

    Returns:
        The OutcomeBucket string value for this play.
    """
    play_type = row[COL.PLAY_TYPE]

    # --- Scrambles (check first — nflverse tags these as play_type="run") ---
    if row.get(COL.QB_SCRAMBLE, 0) == 1:
        if row.get(COL.FUMBLE_LOST, 0) == 1:
            return OutcomeBucket.FUMBLE
        yds = row.get(COL.YARDS_GAINED, 0) or 0
        if yds >= bucket_cfg.scramble_pos_min:
            return OutcomeBucket.SCRAMBLE_POS
        return OutcomeBucket.SCRAMBLE_NEG

    # --- Passing plays ---
    if play_type == PlayType.PASS:
        # Sacks — default all to SACK_HALF (no PFF data for attribution)
        if row.get(COL.SACK, 0) == 1:
            if row.get(COL.FUMBLE_LOST, 0) == 1:
                return OutcomeBucket.FUMBLE
            return OutcomeBucket.SACK_HALF

        # Interceptions
        if row.get(COL.INTERCEPTION, 0) == 1:
            return OutcomeBucket.INT

        # Fumble on a pass play (non-sack, e.g. catch-fumble)
        if row.get(COL.FUMBLE_LOST, 0) == 1:
            return OutcomeBucket.FUMBLE

        # Incompletions vs throwaways
        if row.get(COL.COMPLETE_PASS, 0) == 0:
            air_yards = row.get(COL.AIR_YARDS)
            pass_loc = row.get(COL.PASS_LOCATION)
            yds_gained = row.get(COL.YARDS_GAINED)
            if _is_throwaway(air_yards, pass_loc, yds_gained):
                return OutcomeBucket.THROWAWAY
            return OutcomeBucket.INCOMP

        # Completions — classify by air yards and TD
        air_yards = row.get(COL.AIR_YARDS)
        if air_yards is None or pd.isna(air_yards):
            air_yards = 0.0

        if row.get(COL.TOUCHDOWN, 0) == 1:
            if air_yards >= bucket_cfg.td_deep_min:
                return OutcomeBucket.TD_DEEP
            return OutcomeBucket.TD_SHORT

        if air_yards <= bucket_cfg.short_comp_max:
            return OutcomeBucket.SHORT_COMP
        if air_yards <= bucket_cfg.med_comp_max:
            return OutcomeBucket.MED_COMP
        return OutcomeBucket.DEEP_COMP

    # --- Rushing plays ---
    if play_type == PlayType.RUN:
        if row.get(COL.FUMBLE_LOST, 0) == 1:
            return OutcomeBucket.FUMBLE

        yds = row.get(COL.YARDS_GAINED, 0)
        if yds is None or pd.isna(yds):
            yds = 0

        if row.get(COL.TOUCHDOWN, 0) == 1:
            # Rushing TDs go into RUSH_LONG (highest value bucket)
            return OutcomeBucket.RUSH_LONG

        if yds <= bucket_cfg.rush_short_max:
            return OutcomeBucket.RUSH_SHORT
        if yds <= bucket_cfg.rush_med_max:
            return OutcomeBucket.RUSH_MED
        return OutcomeBucket.RUSH_LONG

    # Fallback — shouldn't happen after cleaning
    return OutcomeBucket.INCOMP


def classify_all_plays(df: pd.DataFrame, bucket_cfg: BucketConfig) -> pd.DataFrame:
    """Apply classify_play to every row, adding the outcome_bucket column.

    Args:
        df: Cleaned PBP DataFrame.
        bucket_cfg: Bucket boundary configuration.

    Returns:
        DataFrame with DCOL.OUTCOME_BUCKET column added.
    """
    df = df.copy()
    df[DCOL.OUTCOME_BUCKET] = df.apply(
        lambda row: classify_play(row, bucket_cfg), axis=1
    )
    # Print bucket distribution
    counts = df[DCOL.OUTCOME_BUCKET].value_counts()
    print("Bucket distribution:")
    for bucket, count in counts.items():
        print(f"  {bucket:20s} {count:>8,}")
    return df
