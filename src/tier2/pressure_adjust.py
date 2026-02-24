"""Pressure adjustment — normalize for OL quality.

Gives every QB the same expected pressure rate by splitting performance
into clean-pocket and under-pressure buckets, then weighting by the
league-average pressure rate. A QB who performs well under pressure gets
credit; a QB behind a terrible OL isn't punished for facing more pressure
than average.

Applies Bayesian shrinkage for QBs with small pressure samples.

NOTE: Pressure adjustment disabled by default (cqb.pressure_adjustment=false).
Validation showed the qb_hit/sack proxy (~60% recall) introduces more noise
than signal. Re-enable when PFF pressure rates are available.
See VALIDATION_REPORT.md, split-half results: cQB r=0.386 vs wPV+ r=0.439.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.data.schema import COL, DCOL
from src.utils.config import CQBConfig

logger = logging.getLogger(__name__)


def compute_league_pressure_rate(plays: pd.DataFrame) -> float:
    """Compute the league-wide pressure rate across all pass plays.

    Args:
        plays: Play-level DataFrame with under_pressure column.

    Returns:
        League-average pressure rate (0-1).
    """
    pass_plays = plays[plays[COL.PASSER_PLAYER_ID].notna()]
    if len(pass_plays) == 0:
        return 0.30  # fallback
    rate = float(pass_plays[DCOL.UNDER_PRESSURE].mean())
    logger.info(f"League pressure rate: {rate:.4f} ({len(pass_plays):,} plays)")
    return rate


def compute_pressure_adjusted_wpv(
    plays: pd.DataFrame,
    weight_lookup: dict[str, float],
    cqb_cfg: CQBConfig,
    league_pressure_rate: float | None = None,
) -> pd.DataFrame:
    """Compute pressure-adjusted wPV_air for each QB.

    Splits each QB's plays into clean-pocket and under-pressure groups,
    computes wPV_air in each, then reweights by league-average pressure
    rate. Applies Bayesian shrinkage for QBs with few pressured plays.

    Args:
        plays: DataFrame with outcome_bucket_air and under_pressure columns.
        weight_lookup: Bucket → normalized weight mapping.
        cqb_cfg: cQB config with shrinkage parameters.
        league_pressure_rate: Pre-computed rate, or None to compute from data.

    Returns:
        Player-level DataFrame with wpv_air_clean, wpv_air_pressure,
        wpv_air_adjusted columns.
    """
    df = plays.copy()

    # Only eligible plays: valid air bucket, valid passer
    df = df[
        df[DCOL.OUTCOME_BUCKET_AIR].notna()
        & df[COL.PASSER_PLAYER_ID].notna()
    ].copy()

    if len(df) == 0:
        return pd.DataFrame()

    # Map air buckets to weights
    df["play_weight_air"] = df[DCOL.OUTCOME_BUCKET_AIR].map(weight_lookup).fillna(0.0)

    # Compute league pressure rate
    if league_pressure_rate is None:
        league_pressure_rate = compute_league_pressure_rate(plays)

    # Split into clean pocket and under pressure
    clean = df[df[DCOL.UNDER_PRESSURE] == 0]
    pressure = df[df[DCOL.UNDER_PRESSURE] == 1]

    # League-average pressure wPV (for shrinkage baseline)
    if len(pressure) > 0:
        league_avg_pressure_wpv = (
            pressure["play_weight_air"].sum() / len(pressure)
        )
    else:
        league_avg_pressure_wpv = 0.0

    # Aggregate per player-season: clean pocket
    clean_agg = _aggregate_wpv(clean, "clean")

    # Aggregate per player-season: under pressure
    pressure_agg = _aggregate_wpv(pressure, "pressure")

    # Total plays per player-season
    total_agg = df.groupby([COL.PASSER_PLAYER_ID, COL.SEASON]).agg(
        player_name=(COL.PASSER_PLAYER_NAME, "first"),
        total_plays=(DCOL.OUTCOME_BUCKET_AIR, "count"),
    ).reset_index()
    total_agg = total_agg.rename(columns={
        COL.PASSER_PLAYER_ID: "player_id",
        COL.SEASON: "season",
    })

    # Merge
    result = total_agg.merge(clean_agg, on=["player_id", "season"], how="left")
    result = result.merge(pressure_agg, on=["player_id", "season"], how="left")

    # Fill NaN for QBs with no pressure/clean plays
    result["wpv_air_clean"] = result["wpv_air_clean"].fillna(0.0)
    result["wpv_air_pressure"] = result["wpv_air_pressure"].fillna(0.0)
    result["n_pressure"] = result["n_pressure"].fillna(0).astype(int)
    result["n_clean"] = result["n_clean"].fillna(0).astype(int)

    # Apply Bayesian shrinkage on pressure performance
    k = cqb_cfg.pressure_shrinkage_k
    result["wpv_air_pressure_shrunk"] = (
        (result["n_pressure"] * result["wpv_air_pressure"]
         + k * league_avg_pressure_wpv)
        / (result["n_pressure"] + k)
    )

    # Pressure-adjusted wPV
    result["wpv_air_adjusted"] = (
        result["wpv_air_clean"] * (1 - league_pressure_rate)
        + result["wpv_air_pressure_shrunk"] * league_pressure_rate
    )

    result["league_pressure_rate"] = league_pressure_rate
    result["league_avg_pressure_wpv"] = league_avg_pressure_wpv

    logger.info(
        f"Pressure adjustment: {len(result)} player-seasons, "
        f"league pressure rate={league_pressure_rate:.4f}, "
        f"shrinkage k={k}"
    )

    return result


def _aggregate_wpv(
    df: pd.DataFrame,
    label: str,
) -> pd.DataFrame:
    """Aggregate wPV_air for a subset of plays.

    Args:
        df: Subset of plays (clean or pressure).
        label: 'clean' or 'pressure' — used for column naming.

    Returns:
        Player-season aggregation with wpv_air_{label} and n_{label}.
    """
    if len(df) == 0:
        return pd.DataFrame(columns=[
            "player_id", "season", f"wpv_air_{label}", f"n_{label}"
        ])

    agg = df.groupby([COL.PASSER_PLAYER_ID, COL.SEASON]).agg(
        weighted_sum=("play_weight_air", "sum"),
        n_plays=("play_weight_air", "count"),
    ).reset_index()

    agg = agg.rename(columns={
        COL.PASSER_PLAYER_ID: "player_id",
        COL.SEASON: "season",
    })

    agg[f"wpv_air_{label}"] = agg["weighted_sum"] / agg["n_plays"]
    agg[f"n_{label}"] = agg["n_plays"]

    return agg[["player_id", "season", f"wpv_air_{label}", f"n_{label}"]]


def compute_wpv_air_no_pressure(
    plays: pd.DataFrame,
    weight_lookup: dict[str, float],
    min_dropbacks: int = 100,
) -> pd.DataFrame:
    """Compute wPV_air per player WITHOUT pressure adjustment (bypass).

    Used when cqb.pressure_adjustment=false. Returns the same schema as
    compute_pressure_adjusted_wpv() so downstream code works unchanged.

    Args:
        plays: DataFrame with outcome_bucket_air column.
        weight_lookup: Bucket -> normalized weight mapping.
        min_dropbacks: Minimum plays for inclusion.

    Returns:
        Player-level DataFrame with wpv_air_adjusted = wpv_air (unadjusted).
    """
    df = plays.copy()

    # Only eligible plays: valid air bucket, valid passer
    df = df[
        df[DCOL.OUTCOME_BUCKET_AIR].notna()
        & df[COL.PASSER_PLAYER_ID].notna()
    ].copy()

    if len(df) == 0:
        return pd.DataFrame()

    # Map air buckets to weights
    df["play_weight_air"] = df[DCOL.OUTCOME_BUCKET_AIR].map(weight_lookup).fillna(0.0)

    # Aggregate per player-season
    agg = df.groupby([COL.PASSER_PLAYER_ID, COL.SEASON]).agg(
        player_name=(COL.PASSER_PLAYER_NAME, "first"),
        total_plays=(DCOL.OUTCOME_BUCKET_AIR, "count"),
        weighted_sum_air=("play_weight_air", "sum"),
    ).reset_index()

    agg = agg.rename(columns={
        COL.PASSER_PLAYER_ID: "player_id",
        COL.SEASON: "season",
    })

    agg["wpv_air"] = agg["weighted_sum_air"] / agg["total_plays"]
    # No pressure adjustment — wpv_air_adjusted = wpv_air
    agg["wpv_air_adjusted"] = agg["wpv_air"]
    # Populate columns expected by downstream (assemble_cqb)
    agg["wpv_air_clean"] = agg["wpv_air"]
    agg["n_pressure"] = 0
    agg["wpv_air_pressure_shrunk"] = 0.0

    # Filter by minimum dropbacks
    agg = agg[agg["total_plays"] >= min_dropbacks].copy()

    logger.info(
        f"Pressure adjustment SKIPPED: {len(agg)} player-seasons, "
        f"using raw wPV_air as wpv_air_adjusted"
    )

    return agg.sort_values("wpv_air_adjusted", ascending=False).reset_index(drop=True)
