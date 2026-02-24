"""cQB (Context-Free QB Index) assembly — Tier 2 final output.

Supports two formula versions:

v1 (original 4-component):
    cQB_raw = wPV_air_adjusted + cpoe_bonus + sack_penalty + int_penalty
    Known issue: double-counts sack/INT penalties already in wPV bucket weights.

v2 (simplified 2-component):
    cQB_raw = wPV_partial_yac + cpoe_bonus
    Removes sack/INT penalty double-counting. Uses partial YAC credit (xYAC).

Scaled to an index where 100 = league average.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.data.schema import COL, DCOL
from src.utils.config import CQBConfig
from src.utils.constants import OutcomeBucket

logger = logging.getLogger(__name__)


def compute_player_rates(
    plays: pd.DataFrame,
    min_dropbacks: int = 100,
) -> pd.DataFrame:
    """Compute per-player sack rate and INT rate for cQB penalties.

    Args:
        plays: Play-level DataFrame with outcome_bucket.
        min_dropbacks: Minimum plays for inclusion.

    Returns:
        Player-season DataFrame with sack_rate, int_rate, total_dropbacks.
    """
    df = plays[plays[COL.PASSER_PLAYER_ID].notna()].copy()

    # Count dropbacks (all passing plays attributed to the passer)
    total = df.groupby([COL.PASSER_PLAYER_ID, COL.SEASON]).size().reset_index(name="total_dropbacks")

    # Sack count — use SACK_HALF (QB-attributable portion, so use half the rate)
    sacks = df[df[DCOL.OUTCOME_BUCKET] == OutcomeBucket.SACK_HALF].groupby(
        [COL.PASSER_PLAYER_ID, COL.SEASON]
    ).size().reset_index(name="sack_count")

    # INT count
    ints = df[df[DCOL.OUTCOME_BUCKET] == OutcomeBucket.INT].groupby(
        [COL.PASSER_PLAYER_ID, COL.SEASON]
    ).size().reset_index(name="int_count")

    # Merge
    result = total.merge(sacks, on=[COL.PASSER_PLAYER_ID, COL.SEASON], how="left")
    result = result.merge(ints, on=[COL.PASSER_PLAYER_ID, COL.SEASON], how="left")
    result["sack_count"] = result["sack_count"].fillna(0).astype(int)
    result["int_count"] = result["int_count"].fillna(0).astype(int)

    # Rates — sack rate uses half (SACK_HALF attribution)
    result["sack_rate"] = (result["sack_count"] / result["total_dropbacks"]) * 0.5
    result["int_rate"] = result["int_count"] / result["total_dropbacks"]

    result = result.rename(columns={
        COL.PASSER_PLAYER_ID: "player_id",
        COL.SEASON: "season",
    })

    # Filter by minimum dropbacks
    result = result[result["total_dropbacks"] >= min_dropbacks].copy()

    return result


def assemble_cqb_v1(
    pressure_adjusted: pd.DataFrame,
    player_cpoe: pd.DataFrame,
    player_rates: pd.DataFrame,
    cqb_cfg: CQBConfig,
) -> pd.DataFrame:
    """Assemble cQB v1 index (original 4-component formula).

    Formula:
        cQB_raw = wPV_air_adjusted + cpoe_bonus + sack_penalty + int_penalty
        cQB = (cQB_raw / league_avg_cQB_raw) * 100

    Args:
        pressure_adjusted: DataFrame with wpv_air_adjusted per player-season.
        player_cpoe: DataFrame with mean_cpoe per player-season.
        player_rates: DataFrame with sack_rate, int_rate per player-season.
        cqb_cfg: cQB configuration with component weights.

    Returns:
        Player-season DataFrame with cQB index and all components.
    """
    # Start from pressure-adjusted base
    df = pressure_adjusted[["player_id", "player_name", "season",
                            "total_plays", "wpv_air_adjusted",
                            "wpv_air_clean", "n_pressure",
                            "wpv_air_pressure_shrunk"]].copy()

    # Filter by minimum dropbacks
    df = df[df["total_plays"] >= cqb_cfg.min_dropbacks].copy()

    if len(df) == 0:
        logger.warning("No qualifying QBs for cQB v1 computation")
        return pd.DataFrame()

    # Merge CPOE
    if len(player_cpoe) > 0:
        df = df.merge(
            player_cpoe[["player_id", "season", "mean_cpoe"]],
            on=["player_id", "season"],
            how="left",
        )
    else:
        df["mean_cpoe"] = 0.0
    df["mean_cpoe"] = df["mean_cpoe"].fillna(0.0)

    # Merge rates
    if len(player_rates) > 0:
        df = df.merge(
            player_rates[["player_id", "season", "sack_rate", "int_rate"]],
            on=["player_id", "season"],
            how="left",
        )
    else:
        df["sack_rate"] = 0.0
        df["int_rate"] = 0.0
    df["sack_rate"] = df["sack_rate"].fillna(0.0)
    df["int_rate"] = df["int_rate"].fillna(0.0)

    # League averages for penalty baselines
    league_avg_sack_rate = df["sack_rate"].mean()
    league_avg_int_rate = df["int_rate"].mean()

    # Component calculations
    df["cpoe_bonus"] = df["mean_cpoe"] * cqb_cfg.cpoe_weight

    df["sack_penalty"] = (
        (df["sack_rate"] - league_avg_sack_rate) * cqb_cfg.sack_penalty_weight
    )

    df["int_penalty"] = (
        (df["int_rate"] - league_avg_int_rate) * cqb_cfg.int_penalty_weight
    )

    # Assemble cQB_raw
    df["cqb_raw"] = (
        df["wpv_air_adjusted"]
        + df["cpoe_bonus"]
        + df["sack_penalty"]
        + df["int_penalty"]
    )

    # Scale to index (100 = league average)
    league_avg_cqb_raw = df["cqb_raw"].mean()
    if abs(league_avg_cqb_raw) < 1e-10:
        df["cqb"] = 100.0
    else:
        df["cqb"] = (df["cqb_raw"] / league_avg_cqb_raw) * 100.0

    logger.info(
        f"cQB v1 assembled: {len(df)} QBs, "
        f"league avg cQB_raw={league_avg_cqb_raw:.4f}, "
        f"cQB range=[{df['cqb'].min():.1f}, {df['cqb'].max():.1f}]"
    )

    # Store metadata
    df["league_avg_sack_rate"] = league_avg_sack_rate
    df["league_avg_int_rate"] = league_avg_int_rate
    df["league_avg_cqb_raw"] = league_avg_cqb_raw
    df["formula_version"] = "v1"

    return df.sort_values("cqb", ascending=False).reset_index(drop=True)


def assemble_cqb_v2(
    wpv_base: pd.DataFrame,
    player_cpoe: pd.DataFrame,
    cqb_cfg: CQBConfig,
) -> pd.DataFrame:
    """Assemble cQB v2 index (simplified 2-component formula).

    Formula:
        cQB_raw = wPV_partial_yac + (mean_cpoe * cpoe_weight)
        cQB = (cQB_raw / league_avg_cQB_raw) * 100

    The wPV weights already penalize sacks and INTs through bucket weights.
    CPOE adds completion-skill signal. Two components, minimal noise compounding.

    Args:
        wpv_base: DataFrame with wpv_air_adjusted per player-season.
            (wpv_air_adjusted may be pressure-adjusted or raw depending on config.)
        player_cpoe: DataFrame with mean_cpoe per player-season.
        cqb_cfg: cQB configuration with cpoe_weight.

    Returns:
        Player-season DataFrame with cQB v2 index and components.
    """
    # Start from wPV base
    df = wpv_base[["player_id", "player_name", "season",
                    "total_plays", "wpv_air_adjusted"]].copy()

    # Also keep optional columns if present
    for col in ["wpv_air_clean", "n_pressure", "wpv_air_pressure_shrunk"]:
        if col in wpv_base.columns:
            df[col] = wpv_base[col].values

    # Filter by minimum dropbacks
    df = df[df["total_plays"] >= cqb_cfg.min_dropbacks].copy()

    if len(df) == 0:
        logger.warning("No qualifying QBs for cQB v2 computation")
        return pd.DataFrame()

    # Merge CPOE
    if len(player_cpoe) > 0:
        df = df.merge(
            player_cpoe[["player_id", "season", "mean_cpoe"]],
            on=["player_id", "season"],
            how="left",
        )
    else:
        df["mean_cpoe"] = 0.0
    df["mean_cpoe"] = df["mean_cpoe"].fillna(0.0)

    # Component calculations (2 components only)
    df["cpoe_bonus"] = df["mean_cpoe"] * cqb_cfg.cpoe_weight

    # Assemble cQB_raw — simplified: wPV + CPOE only
    df["cqb_raw"] = df["wpv_air_adjusted"] + df["cpoe_bonus"]

    # Scale to index (100 = league average)
    league_avg_cqb_raw = df["cqb_raw"].mean()
    if abs(league_avg_cqb_raw) < 1e-10:
        df["cqb"] = 100.0
    else:
        df["cqb"] = (df["cqb_raw"] / league_avg_cqb_raw) * 100.0

    logger.info(
        f"cQB v2 assembled: {len(df)} QBs, "
        f"league avg cQB_raw={league_avg_cqb_raw:.4f}, "
        f"cQB range=[{df['cqb'].min():.1f}, {df['cqb'].max():.1f}]"
    )

    # Store metadata
    df["league_avg_cqb_raw"] = league_avg_cqb_raw
    df["formula_version"] = "v2"

    return df.sort_values("cqb", ascending=False).reset_index(drop=True)


def assemble_cqb(
    pressure_adjusted: pd.DataFrame,
    player_cpoe: pd.DataFrame,
    player_rates: pd.DataFrame,
    cqb_cfg: CQBConfig,
) -> pd.DataFrame:
    """Assemble cQB using the configured formula version.

    Dispatches to assemble_cqb_v1() or assemble_cqb_v2() based on
    cqb_cfg.formula_version.

    Args:
        pressure_adjusted: DataFrame with wpv_air_adjusted per player-season.
        player_cpoe: DataFrame with mean_cpoe per player-season.
        player_rates: DataFrame with sack_rate, int_rate per player-season.
        cqb_cfg: cQB configuration.

    Returns:
        Player-season DataFrame with cQB index.
    """
    version = cqb_cfg.formula_version

    if version == "v2":
        return assemble_cqb_v2(pressure_adjusted, player_cpoe, cqb_cfg)
    elif version == "v1":
        return assemble_cqb_v1(pressure_adjusted, player_cpoe, player_rates, cqb_cfg)
    else:
        raise ValueError(f"Unknown formula_version: {version!r}. Use 'v1' or 'v2'.")


def run_tier2_pipeline(
    plays: pd.DataFrame,
    weight_table: pd.DataFrame,
    model_artifact: dict,
    model_cfg,
    cqb_cfg: CQBConfig,
    bucket_cfg,
    season: int | None = None,
    xyac_artifact: dict | None = None,
) -> pd.DataFrame:
    """Run the full Tier 2 pipeline: CPOE -> YAC strip -> [pressure adjust] -> cQB.

    This is the high-level orchestrator that chains all Tier 2 modules.
    Respects config flags for yac_method, pressure_adjustment, and formula_version.

    Args:
        plays: Feature-engineered, filtered play DataFrame.
        weight_table: Calibrated weight table from Tier 1.
        model_artifact: Trained CPOE model artifact.
        model_cfg: Model configuration.
        cqb_cfg: cQB configuration.
        bucket_cfg: Bucket boundary config.
        season: If provided, compute cQB for this season only.
        xyac_artifact: Trained xYAC model artifact (required when yac_method="partial").

    Returns:
        cQB leaderboard DataFrame.
    """
    from src.tier2.cpoe_model import compute_play_cpoe, compute_player_cpoe
    from src.tier2.yac_strip import strip_yac, compute_wpv_air
    from src.tier2.pressure_adjust import (
        compute_pressure_adjusted_wpv,
        compute_league_pressure_rate,
        compute_wpv_air_no_pressure,
    )

    # Build weight lookup
    weight_lookup = dict(zip(weight_table["bucket"], weight_table["weight_normalized"]))

    df = plays.copy()
    if season is not None:
        df = df[df[COL.SEASON] == season]

    print(f"  Tier 2 pipeline: {len(df):,} plays for season {season}")
    print(f"  Config: yac_method={cqb_cfg.yac_method}, "
          f"pressure_adjustment={cqb_cfg.pressure_adjustment}, "
          f"formula={cqb_cfg.formula_version}")

    # Step 1: Compute per-play CPOE
    print("  -> Computing per-play CPOE...")
    df = compute_play_cpoe(df, model_artifact, model_cfg.features)

    # Step 2: Strip YAC (dispatches based on yac_method config)
    print(f"  -> Stripping YAC ({cqb_cfg.yac_method} method)...")
    df = strip_yac(df, bucket_cfg, cqb_cfg, xyac_artifact=xyac_artifact)

    # Step 3: Pressure adjustment (or bypass)
    if cqb_cfg.pressure_adjustment:
        # Pressure adjustment enabled: validation showed the qb_hit/sack proxy (~60% recall)
        # introduces more noise than signal. Re-enable when PFF pressure rates are available.
        # See VALIDATION_REPORT.md, split-half results: cQB r=0.386 vs wPV+ r=0.439.
        print("  -> Computing pressure adjustment...")
        league_pressure_rate = compute_league_pressure_rate(df)
        wpv_base = compute_pressure_adjusted_wpv(
            df, weight_lookup, cqb_cfg, league_pressure_rate
        )
    else:
        print("  -> Pressure adjustment DISABLED (using raw wPV_air)...")
        wpv_base = compute_wpv_air_no_pressure(
            df, weight_lookup, min_dropbacks=cqb_cfg.min_dropbacks
        )

    # Step 4: Player-level CPOE
    print("  -> Aggregating player CPOE...")
    player_cpoe = compute_player_cpoe(df, min_dropbacks=cqb_cfg.min_dropbacks)

    # Step 5: Player rates (sack, INT) — needed for v1, computed anyway for diagnostics
    print("  -> Computing player sack/INT rates...")
    player_rates = compute_player_rates(df, min_dropbacks=cqb_cfg.min_dropbacks)

    # Step 6: Assemble cQB (dispatches based on formula_version config)
    print(f"  -> Assembling cQB index ({cqb_cfg.formula_version})...")
    cqb_lb = assemble_cqb(wpv_base, player_cpoe, player_rates, cqb_cfg)

    if season is not None and len(cqb_lb) > 0:
        cqb_lb["season"] = season

    return cqb_lb
