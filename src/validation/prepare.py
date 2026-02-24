"""Validation data preparation — compute all metrics at player-season-half level.

Computes our metrics (wPV+, cQB, CPOE) and comparison metrics (EPA/play,
passer_rating, ANY/A, nflverse CPOE) for each player-season and
player-season-half.  Outputs a single consolidated DataFrame.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.schema import COL, DCOL
from src.utils.config import (
    ValidationConfig,
    CQBConfig,
    PipelineConfig,
    ModelConfig,
    BucketConfig,
)
from src.utils.constants import PASSING_BUCKETS, OutcomeBucket
from src.utils.io import write_parquet
from src.tier1.compute_wpv import compute_player_wpv
from src.tier1.normalize import compute_wpv_plus

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Traditional stat helpers
# ---------------------------------------------------------------------------

def _passer_rating(comp: int, att: int, yds: float, td: int, interceptions: int) -> float:
    """Compute standard NFL passer rating."""
    if att == 0:
        return 0.0
    a = max(0.0, min(2.375, ((comp / att) - 0.3) * 5))
    b = max(0.0, min(2.375, ((yds / att) - 3) * 0.25))
    c = max(0.0, min(2.375, (td / att) * 20))
    d = max(0.0, min(2.375, 2.375 - ((interceptions / att) * 25)))
    return ((a + b + c + d) / 6) * 100


def _any_a(pass_yds: float, tds: int, ints: int, sack_yds_lost: float,
           att: int, sacks: int) -> float:
    """Compute Adjusted Net Yards per Attempt."""
    denom = att + sacks
    if denom == 0:
        return 0.0
    return (pass_yds + 20 * tds - 45 * ints - sack_yds_lost) / denom


# ---------------------------------------------------------------------------
# Comparison metrics from raw play data
# ---------------------------------------------------------------------------

def compute_comparison_metrics(plays: pd.DataFrame, min_dropbacks: int) -> pd.DataFrame:
    """Compute EPA/play, passer_rating, ANY/A, cpoe_nfl from raw plays.

    Args:
        plays: Play-level DataFrame (filtered, with feature columns).
        min_dropbacks: Minimum dropbacks for inclusion.

    Returns:
        Player-level DataFrame with comparison metrics.
    """
    df = plays[plays[COL.PASSER_PLAYER_ID].notna()].copy()
    if len(df) == 0:
        return pd.DataFrame()

    # Identify play types
    is_sack = df[COL.SACK].fillna(0).astype(int) == 1
    is_complete = df[COL.COMPLETE_PASS].fillna(0).astype(int) == 1
    is_td = df[COL.TOUCHDOWN].fillna(0).astype(int) == 1
    is_int = df[COL.INTERCEPTION].fillna(0).astype(int) == 1

    df["_is_attempt"] = (~is_sack).astype(int)
    df["_is_completion"] = is_complete.astype(int)
    df["_is_pass_td"] = (is_td & ~is_sack).astype(int)
    df["_is_int"] = is_int.astype(int)
    df["_is_sack"] = is_sack.astype(int)
    df["_pass_yards"] = np.where(is_complete, df[COL.YARDS_GAINED].fillna(0), 0.0)
    df["_sack_yards_lost"] = np.where(is_sack, -df[COL.YARDS_GAINED].fillna(0), 0.0)
    df["_epa"] = df[COL.EPA].fillna(0.0)
    df["_cpoe_nfl"] = df[COL.CPOE]  # keep NaN to compute mean

    agg = df.groupby(COL.PASSER_PLAYER_ID).agg(
        player_name=(COL.PASSER_PLAYER_NAME, "first"),
        dropbacks=(COL.PASSER_PLAYER_ID, "size"),
        attempts=("_is_attempt", "sum"),
        completions=("_is_completion", "sum"),
        passing_tds=("_is_pass_td", "sum"),
        interceptions=("_is_int", "sum"),
        sacks=("_is_sack", "sum"),
        passing_yards=("_pass_yards", "sum"),
        sack_yards_lost=("_sack_yards_lost", "sum"),
        total_epa=("_epa", "sum"),
        cpoe_nfl=("_cpoe_nfl", "mean"),
    ).reset_index().rename(columns={COL.PASSER_PLAYER_ID: "player_id"})

    agg = agg[agg["dropbacks"] >= min_dropbacks].copy()
    if len(agg) == 0:
        return pd.DataFrame()

    agg["epa_per_play"] = agg["total_epa"] / agg["dropbacks"]
    agg["yards_per_attempt"] = np.where(
        agg["attempts"] > 0, agg["passing_yards"] / agg["attempts"], 0.0
    )
    agg["td_rate"] = agg["passing_tds"] / agg["dropbacks"]
    agg["int_rate"] = agg["interceptions"] / agg["dropbacks"]

    agg["passer_rating"] = agg.apply(
        lambda r: _passer_rating(
            int(r["completions"]), int(r["attempts"]),
            r["passing_yards"], int(r["passing_tds"]), int(r["interceptions"])
        ),
        axis=1,
    )

    agg["any_a"] = agg.apply(
        lambda r: _any_a(
            r["passing_yards"], int(r["passing_tds"]),
            int(r["interceptions"]), r["sack_yards_lost"],
            int(r["attempts"]), int(r["sacks"])
        ),
        axis=1,
    )

    keep = [
        "player_id", "player_name", "dropbacks",
        "epa_per_play", "cpoe_nfl", "passer_rating", "any_a",
        "yards_per_attempt", "td_rate", "int_rate",
        "completions", "attempts", "passing_yards", "passing_tds",
        "interceptions", "sacks", "sack_yards_lost",
    ]
    return agg[keep]


# ---------------------------------------------------------------------------
# Our metric computation (wPV+ and cQB)
# ---------------------------------------------------------------------------

def _compute_wpv_plus_for_plays(
    plays: pd.DataFrame,
    weight_table: pd.DataFrame,
    min_dropbacks: int,
) -> pd.DataFrame:
    """Compute wPV+ for qualifying QBs from a set of plays."""
    weight_lookup = dict(zip(weight_table["bucket"], weight_table["weight_normalized"]))
    agg = compute_player_wpv(plays, weight_lookup, COL.PASSER_PLAYER_ID, PASSING_BUCKETS)
    agg = agg[agg["total_plays"] >= min_dropbacks].copy()

    if len(agg) == 0:
        return pd.DataFrame(columns=["player_id", "player_name", "wpv_plus"])

    league_avg = (agg["wpv"] * agg["total_plays"]).sum() / agg["total_plays"].sum()
    if abs(league_avg) < 1e-10:
        agg["wpv_plus"] = 100.0
    else:
        agg["wpv_plus"] = (agg["wpv"] / league_avg) * 100.0

    return agg[["player_id", "player_name", "wpv_plus"]]


def _cqb_cfg_for_min_db(cqb_cfg: CQBConfig, min_dropbacks: int) -> CQBConfig:
    """Return a CQBConfig with adjusted min_dropbacks."""
    return CQBConfig(
        cpoe_weight=cqb_cfg.cpoe_weight,
        exclude_screens=cqb_cfg.exclude_screens,
        exclude_garbage_time=cqb_cfg.exclude_garbage_time,
        min_dropbacks=min_dropbacks,
        yac_method=cqb_cfg.yac_method,
        pressure_adjustment=cqb_cfg.pressure_adjustment,
        formula_version=cqb_cfg.formula_version,
        sack_penalty_weight=cqb_cfg.sack_penalty_weight,
        int_penalty_weight=cqb_cfg.int_penalty_weight,
        pressure_shrinkage_k=cqb_cfg.pressure_shrinkage_k,
        min_pressured_dropbacks=cqb_cfg.min_pressured_dropbacks,
        xyac=cqb_cfg.xyac,
    )


def _compute_cqb_for_plays(
    plays: pd.DataFrame,
    weight_table: pd.DataFrame,
    model_artifact: dict,
    model_cfg: ModelConfig,
    cqb_cfg: CQBConfig,
    bucket_cfg: BucketConfig,
    min_dropbacks: int,
    xyac_artifact: dict | None = None,
) -> pd.DataFrame:
    """Compute cQB and our CPOE for qualifying QBs from a set of plays."""
    from src.tier2.cpoe_model import compute_play_cpoe, compute_player_cpoe
    from src.tier2.yac_strip import strip_yac
    from src.tier2.pressure_adjust import (
        compute_pressure_adjusted_wpv,
        compute_league_pressure_rate,
        compute_wpv_air_no_pressure,
    )
    from src.tier2.compute_cqb import assemble_cqb, compute_player_rates

    weight_lookup = dict(zip(weight_table["bucket"], weight_table["weight_normalized"]))
    adj_cfg = _cqb_cfg_for_min_db(cqb_cfg, min_dropbacks)

    df = plays.copy()
    try:
        df = compute_play_cpoe(df, model_artifact, model_cfg.features)
        df = strip_yac(df, bucket_cfg, adj_cfg, xyac_artifact=xyac_artifact)

        if adj_cfg.pressure_adjustment:
            league_pr = compute_league_pressure_rate(df)
            wpv_base = compute_pressure_adjusted_wpv(df, weight_lookup, adj_cfg, league_pr)
        else:
            wpv_base = compute_wpv_air_no_pressure(df, weight_lookup, min_dropbacks=min_dropbacks)

        player_cpoe = compute_player_cpoe(df, min_dropbacks=min_dropbacks)
        player_rates = compute_player_rates(df, min_dropbacks=min_dropbacks)
        cqb_lb = assemble_cqb(wpv_base, player_cpoe, player_rates, adj_cfg)
    except Exception:
        logger.warning("cQB computation failed for play subset", exc_info=True)
        return pd.DataFrame(columns=["player_id", "cqb", "cpoe_ours"])

    if len(cqb_lb) == 0:
        return pd.DataFrame(columns=["player_id", "cqb", "cpoe_ours"])

    result = cqb_lb[["player_id", "cqb"]].copy()
    if "mean_cpoe" in cqb_lb.columns:
        result["cpoe_ours"] = cqb_lb["mean_cpoe"]
    else:
        result["cpoe_ours"] = np.nan

    return result


# ---------------------------------------------------------------------------
# Combined metric computation for a play subset
# ---------------------------------------------------------------------------

def compute_all_metrics(
    plays: pd.DataFrame,
    weight_table: pd.DataFrame,
    model_artifact: dict | None,
    model_cfg: ModelConfig | None,
    cqb_cfg: CQBConfig | None,
    bucket_cfg: BucketConfig | None,
    min_dropbacks: int,
    xyac_artifact: dict | None = None,
) -> pd.DataFrame:
    """Compute all metrics (ours + comparison) for a set of plays.

    Returns:
        Player-level DataFrame with all metric columns.
    """
    # Comparison metrics (always available)
    comp = compute_comparison_metrics(plays, min_dropbacks)
    if len(comp) == 0:
        return pd.DataFrame()

    # wPV+
    wpv = _compute_wpv_plus_for_plays(plays, weight_table, min_dropbacks)

    # cQB (if Tier 2 artifacts available)
    if model_artifact is not None and model_cfg is not None and cqb_cfg is not None:
        cqb = _compute_cqb_for_plays(
            plays, weight_table, model_artifact, model_cfg,
            cqb_cfg, bucket_cfg, min_dropbacks,
            xyac_artifact=xyac_artifact,
        )
    else:
        cqb = pd.DataFrame(columns=["player_id", "cqb", "cpoe_ours"])

    # Merge everything on player_id (comparison is the base)
    result = comp.copy()
    if len(wpv) > 0:
        result = result.merge(wpv[["player_id", "wpv_plus"]], on="player_id", how="left")
    else:
        result["wpv_plus"] = np.nan

    if len(cqb) > 0:
        result = result.merge(cqb[["player_id", "cqb", "cpoe_ours"]], on="player_id", how="left")
    else:
        result["cqb"] = np.nan
        result["cpoe_ours"] = np.nan

    return result


# ---------------------------------------------------------------------------
# Main preparation orchestrator
# ---------------------------------------------------------------------------

def prepare_validation_data(
    filtered_df: pd.DataFrame,
    weight_table: pd.DataFrame,
    model_artifact: dict | None,
    model_cfg: ModelConfig | None,
    cqb_cfg: CQBConfig | None,
    bucket_cfg: BucketConfig | None,
    pipeline_cfg: PipelineConfig,
    val_cfg: ValidationConfig,
    xyac_artifact: dict | None = None,
) -> pd.DataFrame:
    """Compute all metrics at player-season and player-season-half level.

    Args:
        filtered_df: All plays (all seasons), feature-engineered and filtered.
        weight_table: Calibrated weight table from Tier 1.
        model_artifact: Trained CPOE model (None if Tier 1 only).
        model_cfg: Model config (None if Tier 1 only).
        cqb_cfg: cQB config (None if Tier 1 only).
        bucket_cfg: Bucket boundary config (None if Tier 1 only).
        pipeline_cfg: Pipeline config.
        val_cfg: Validation config.
        xyac_artifact: Trained xYAC model artifact (None if not using partial YAC).

    Returns:
        Consolidated DataFrame saved to output/validation/validation_data.parquet.
    """
    all_records: list[pd.DataFrame] = []
    seasons = val_cfg.seasons

    for season in seasons:
        season_plays = filtered_df[filtered_df[COL.SEASON] == season]
        if len(season_plays) == 0:
            logger.warning(f"No plays for season {season}, skipping")
            continue

        for half in [0, 1, 2]:  # 0=full, 1=first_half, 2=second_half
            if half == 0:
                subset = season_plays
                min_db = val_cfg.min_dropbacks_full
            elif half == 1:
                subset = season_plays[
                    season_plays[COL.WEEK] <= val_cfg.first_half_max_week
                ]
                min_db = val_cfg.min_dropbacks_half
            else:
                subset = season_plays[
                    season_plays[COL.WEEK] > val_cfg.first_half_max_week
                ]
                min_db = val_cfg.min_dropbacks_half

            if len(subset) == 0:
                continue

            logger.info(
                f"Computing metrics: season={season}, half={half}, "
                f"plays={len(subset):,}, min_db={min_db}"
            )

            metrics = compute_all_metrics(
                subset, weight_table, model_artifact, model_cfg,
                cqb_cfg, bucket_cfg, min_db,
                xyac_artifact=xyac_artifact,
            )

            if len(metrics) == 0:
                continue

            metrics["season"] = season
            metrics["half"] = half
            all_records.append(metrics)

    if not all_records:
        logger.error("No validation data produced")
        return pd.DataFrame()

    result = pd.concat(all_records, ignore_index=True)

    # Ensure consistent column order
    ordered_cols = [
        "player_id", "player_name", "season", "half", "dropbacks",
        "wpv_plus", "cqb", "adjusted_cqb", "cpoe_ours",
        "epa_per_play", "cpoe_nfl", "passer_rating", "any_a",
        "yards_per_attempt", "td_rate", "int_rate",
        "wins",
    ]
    extra_cols = [c for c in result.columns if c not in ordered_cols]
    result = result[[c for c in ordered_cols if c in result.columns] + extra_cols]

    # Save
    from src.utils.config import project_root
    out_path = project_root() / val_cfg.output_dir / "validation_data.parquet"
    write_parquet(result, out_path)
    logger.info(f"Validation data saved: {out_path} ({len(result)} rows)")
    print(f"  Validation data: {len(result)} player-season-half records → {out_path}")

    return result
