"""CLI pipeline: ingest -> clean -> feature engineer -> calibrate -> compute -> export.

Usage:
    python scripts/run_pipeline.py --seasons 2020-2024 --tier 1
    python scripts/run_pipeline.py --seasons 2020-2024 --tier 2
    python scripts/run_pipeline.py --seasons 2016-2024 --tier 2 --validate
    python scripts/run_pipeline.py --validate-only
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

# Ensure project root is on sys.path
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import click
import pandas as pd

from src.utils.config import (
    load_data_config,
    load_pipeline_config,
    load_weights_config,
    load_model_config,
    load_cqb_config,
    load_validation_config,
    load_tier3_config,
    project_root,
)
from src.utils.io import read_parquet, write_csv
from src.data.ingest import ingest
from src.data.clean import clean_and_save
from src.features.bucketing import classify_all_plays
from src.features.engineering import engineer_features
from src.features.filters import apply_metric_filters
from src.tier1.calibrate_weights import calibrate_weights, save_weight_table
from src.tier1.normalize import normalize_weights
from src.tier1.compute_wpv import compute_all_wpv
from scripts.export_leaderboards import (
    export_passing_leaderboard,
    export_rushing_leaderboard,
    print_top_n,
)
from src.data.schema import COL

# Configure logging for Tier 2 modules
logging.basicConfig(
    level=logging.INFO,
    format="%(name)s — %(message)s",
)


def parse_seasons(seasons_str: str) -> list[int]:
    """Parse a season range string like '2020-2024' or '2024' into a list.

    Args:
        seasons_str: Either a single year or a range 'YYYY-YYYY'.

    Returns:
        List of season integers.
    """
    if "-" in seasons_str:
        parts = seasons_str.split("-")
        start, end = int(parts[0]), int(parts[1])
        return list(range(start, end + 1))
    return [int(seasons_str)]


def export_cqb_leaderboard(
    cqb_lb: pd.DataFrame,
    season: int | None = None,
    version: str = "",
) -> None:
    """Export a cQB leaderboard to CSV.

    Args:
        cqb_lb: cQB leaderboard DataFrame.
        season: Season label for the filename.
        version: Version suffix (e.g., "_v2") for the filename.
    """
    root = project_root()
    suffix = f"_{season}" if season else ""
    path = root / "output" / "leaderboards" / f"cqb_leaderboard{version}{suffix}.csv"

    cols = [
        "player_id", "player_name", "total_plays", "cqb",
        "wpv_air_adjusted", "mean_cpoe", "cpoe_bonus",
        "cqb_raw",
    ]
    # Include v1 columns if present
    for extra in ["sack_rate", "sack_penalty", "int_rate", "int_penalty"]:
        if extra in cqb_lb.columns:
            cols.append(extra)
    if "formula_version" in cqb_lb.columns:
        cols.append("formula_version")
    if "season" in cqb_lb.columns:
        cols = ["season"] + cols
    out = cqb_lb[[c for c in cols if c in cqb_lb.columns]].copy()
    out = out.sort_values("cqb", ascending=False).reset_index(drop=True)
    out.index = out.index + 1
    out.index.name = "rank"

    write_csv(out, path)
    print(f"cQB leaderboard exported -> {path}")


def print_cqb_top_n(cqb_lb: pd.DataFrame, label: str, n: int = 10) -> None:
    """Pretty-print the top N QBs by cQB.

    Args:
        cqb_lb: cQB leaderboard DataFrame.
        label: Header label.
        n: Number of players to show.
    """
    top = cqb_lb.head(n).copy()
    version = top.get("formula_version", pd.Series(["?"])).iloc[0] if len(top) > 0 else "?"

    has_penalties = "sack_rate" in top.columns and "int_rate" in top.columns

    print(f"\n{'='*72}")
    print(f"  TOP {n} — {label} ({version})")
    print(f"{'='*72}")
    if has_penalties:
        print(f"  {'Rank':<5} {'Player':<22} {'Plays':>6} {'cQB':>7} "
              f"{'wPV_air':>8} {'CPOE':>7} {'Sack%':>7} {'INT%':>7}")
        print(f"  {'-'*5} {'-'*22} {'-'*6} {'-'*7} "
              f"{'-'*8} {'-'*7} {'-'*7} {'-'*7}")
    else:
        print(f"  {'Rank':<5} {'Player':<22} {'Plays':>6} {'cQB':>7} "
              f"{'wPV_air':>8} {'CPOE':>7}")
        print(f"  {'-'*5} {'-'*22} {'-'*6} {'-'*7} "
              f"{'-'*8} {'-'*7}")

    for i, (_, row) in enumerate(top.iterrows(), 1):
        cpoe = row.get("mean_cpoe", 0)
        base_str = (f"  {i:<5} {row['player_name']:<22} {int(row['total_plays']):>6} "
                    f"{row['cqb']:>7.1f} {row['wpv_air_adjusted']:>8.3f} "
                    f"{cpoe:>+7.3f}")
        if has_penalties:
            sack_r = row.get("sack_rate", 0) * 100
            int_r = row.get("int_rate", 0) * 100
            print(f"{base_str} {sack_r:>6.1f}% {int_r:>6.1f}%")
        else:
            print(base_str)
    print(f"{'='*72}\n")


def print_cqb_vs_wpv_comparison(
    cqb_lb: pd.DataFrame,
    pass_lb: pd.DataFrame,
    n: int = 10,
) -> None:
    """Print side-by-side cQB vs wPV+ rankings for the top QBs.

    Args:
        cqb_lb: cQB leaderboard DataFrame.
        pass_lb: wPV+ passing leaderboard DataFrame.
        n: Number of QBs to show.
    """
    # Build wPV+ rank lookup
    wpv_ranked = pass_lb.sort_values("wpv_pass_plus", ascending=False).reset_index(drop=True)
    wpv_ranked["wpv_rank"] = wpv_ranked.index + 1
    wpv_lookup = dict(zip(wpv_ranked["player_id"], wpv_ranked[["wpv_rank", "wpv_pass_plus"]].values.tolist()))

    top = cqb_lb.head(n).copy()

    print(f"\n{'='*78}")
    print(f"  cQB vs wPV+ COMPARISON — Top {n} by cQB")
    print(f"{'='*78}")
    print(f"  {'cQB#':<5} {'Player':<22} {'cQB':>7} {'wPV+#':>6} {'wPV+':>7} {'Delta':>6}  {'Signal'}")
    print(f"  {'-'*5} {'-'*22} {'-'*7} {'-'*6} {'-'*7} {'-'*6}  {'-'*20}")

    for i, (_, row) in enumerate(top.iterrows(), 1):
        pid = row["player_id"]
        cqb_val = row["cqb"]

        wpv_info = wpv_lookup.get(pid, [None, None])
        wpv_rank = wpv_info[0]
        wpv_plus = wpv_info[1]

        if wpv_rank is not None:
            delta = int(wpv_rank) - i  # positive = cQB ranks higher
            if delta > 2:
                signal = "^^ Arm talent"
            elif delta < -2:
                signal = "vv YAC/scheme"
            else:
                signal = "~  Consistent"
            print(f"  {i:<5} {row['player_name']:<22} {cqb_val:>7.1f} "
                  f"{int(wpv_rank):>6} {wpv_plus:>7.1f} {delta:>+6d}  {signal}")
        else:
            print(f"  {i:<5} {row['player_name']:<22} {cqb_val:>7.1f} "
                  f"{'N/A':>6} {'N/A':>7} {'':>6}  Not in wPV+")

    print(f"{'='*78}")
    print("  Delta = wPV+ rank - cQB rank (positive = cQB ranks higher)")
    print(f"{'='*78}\n")


def print_cqb_v1_vs_v2_comparison(
    v1_lb: pd.DataFrame,
    v2_lb: pd.DataFrame,
    n: int = 10,
) -> None:
    """Print side-by-side cQB v1 vs v2 rankings for the top QBs.

    Args:
        v1_lb: cQB v1 leaderboard.
        v2_lb: cQB v2 leaderboard.
        n: Number of QBs to show.
    """
    # Build v1 rank lookup
    v1_ranked = v1_lb.sort_values("cqb", ascending=False).reset_index(drop=True)
    v1_ranked["v1_rank"] = v1_ranked.index + 1
    v1_lookup = dict(zip(v1_ranked["player_id"], v1_ranked[["v1_rank", "cqb"]].values.tolist()))

    top_v2 = v2_lb.head(n).copy()

    print(f"\n{'='*80}")
    print(f"  cQB v1 vs v2 COMPARISON — Top {n} by cQB v2")
    print(f"{'='*80}")
    print(f"  {'v2#':<4} {'Player':<22} {'cQB v2':>8} {'v1#':>4} {'cQB v1':>8} {'Delta':>6}  {'Change'}")
    print(f"  {'-'*4} {'-'*22} {'-'*8} {'-'*4} {'-'*8} {'-'*6}  {'-'*20}")

    for i, (_, row) in enumerate(top_v2.iterrows(), 1):
        pid = row["player_id"]
        v2_val = row["cqb"]

        v1_info = v1_lookup.get(pid, [None, None])
        v1_rank = v1_info[0]
        v1_cqb = v1_info[1]

        if v1_rank is not None:
            delta = int(v1_rank) - i  # positive = v2 ranks higher
            if delta > 3:
                change = "++ v2 boost"
            elif delta < -3:
                change = "-- v2 drop"
            else:
                change = "~  Stable"
            print(f"  {i:<4} {row['player_name']:<22} {v2_val:>8.1f} "
                  f"{int(v1_rank):>4} {v1_cqb:>8.1f} {delta:>+6d}  {change}")
        else:
            print(f"  {i:<4} {row['player_name']:<22} {v2_val:>8.1f} "
                  f"{'N/A':>4} {'N/A':>8} {'':>6}  Not in v1")

    print(f"{'='*80}")
    print("  Delta = v1 rank - v2 rank (positive = v2 ranks higher)")
    print(f"{'='*80}\n")


# ---------------------------------------------------------------------------
# Validation harness runner
# ---------------------------------------------------------------------------

def run_validation_harness(
    filtered_df: pd.DataFrame,
    weight_table: pd.DataFrame,
    model_artifact: dict | None,
    model_cfg,
    cqb_cfg,
    bucket_cfg,
    pipeline_cfg,
    val_cfg,
    xyac_artifact: dict | None = None,
) -> None:
    """Run the full validation harness: prepare data -> all tests -> report."""
    from src.validation.prepare import prepare_validation_data
    from src.validation.split_half import run_split_half
    from src.validation.year_over_year import run_year_over_year
    from src.validation.predictive import run_predictive
    from src.validation.discrimination import run_discrimination
    from src.validation.leaderboards import run_leaderboards
    from src.validation.report import generate_report, print_console_summary

    print("\n" + "=" * 60)
    print("  VALIDATION HARNESS")
    print("=" * 60)

    # Step V1: Prepare validation data
    print("\n-- STEP V1: PREPARE VALIDATION DATA --")
    val_data = prepare_validation_data(
        filtered_df=filtered_df,
        weight_table=weight_table,
        model_artifact=model_artifact,
        model_cfg=model_cfg,
        cqb_cfg=cqb_cfg,
        bucket_cfg=bucket_cfg,
        pipeline_cfg=pipeline_cfg,
        val_cfg=val_cfg,
        xyac_artifact=xyac_artifact,
    )

    if len(val_data) == 0:
        print("  ERROR: No validation data produced. Aborting validation.")
        return

    # Step V2: Split-half stability
    print("\n-- STEP V2: SPLIT-HALF STABILITY --")
    sh_results = run_split_half(val_data, val_cfg)
    if len(sh_results) > 0:
        for _, row in sh_results.iterrows():
            print(f"  {row['metric']:<15} r={row['pearson_r']:.3f}  (n={int(row['n_observations'])})")

    # Step V3: Year-over-year persistence
    print("\n-- STEP V3: YEAR-OVER-YEAR PERSISTENCE --")
    yoy_results = run_year_over_year(val_data, val_cfg)
    if len(yoy_results) > 0:
        for _, row in yoy_results.iterrows():
            print(f"  {row['metric']:<15} r={row['pearson_r']:.3f}  (n={int(row['n_observations'])})")

    # Step V4: Predictive regression
    print("\n-- STEP V4: PREDICTIVE REGRESSION --")
    pred_results = run_predictive(val_data, val_cfg)
    if len(pred_results) > 0:
        # Show summary for ANY/A target
        anya_preds = pred_results[pred_results["target"] == "any_a"]
        if len(anya_preds) > 0:
            print("  Predicting second-half ANY/A:")
            for _, row in anya_preds.iterrows():
                print(f"    {row['predictor']:<15} R2={row['r_squared']:.4f}")

    # Step V5: Discrimination
    print("\n-- STEP V5: DISCRIMINATION --")
    disc_results = run_discrimination(val_data, val_cfg)
    if len(disc_results) > 0:
        for _, row in disc_results.iterrows():
            d_val = row.get("cohens_d_elite_repl", float("nan"))
            print(f"  {row['metric']:<15} Cohen's d (elite vs repl)={d_val:.2f}")

    # Step V6: Leaderboards & rank correlations
    print("\n-- STEP V6: LEADERBOARDS & RANK CORRELATIONS --")
    rank_corr = run_leaderboards(val_data, val_cfg)
    if len(rank_corr) > 0:
        avg_rho = rank_corr.groupby(["metric_1", "metric_2"])["spearman_rho"].mean()
        print(f"  {len(rank_corr)} rank correlation pairs computed")

    # Step V7: Generate report
    print("\n-- STEP V7: GENERATE REPORT --")
    report = generate_report(val_cfg)
    root = project_root()
    print(f"  Report saved -> {root / val_cfg.output_dir / 'VALIDATION_REPORT.md'}")

    # Print console summary
    print_console_summary(val_cfg)


@click.command()
@click.option(
    "--seasons", default="2020-2024",
    help="Season range, e.g. '2020-2024' or '2024'."
)
@click.option(
    "--tier", default=1, type=int,
    help="Max tier to compute (1 = wPV only, 2 = cQB, 3 = WINS)."
)
@click.option(
    "--recalibrate", is_flag=True, default=False,
    help="Force weight recalibration even if weight file exists."
)
@click.option(
    "--alpha", default=None, type=float,
    help="Override ridge alpha for opponent adjustment (Tier 3)."
)
@click.option(
    "--retrain", is_flag=True, default=False,
    help="Force CPOE model retraining (Tier 2)."
)
@click.option(
    "--retrain-xyac", is_flag=True, default=False,
    help="Force xYAC model retraining (Tier 2, partial YAC credit)."
)
@click.option(
    "--force-download", is_flag=True, default=False,
    help="Force re-download of PBP data."
)
@click.option(
    "--validate", is_flag=True, default=False,
    help="Run full validation harness after computing metrics."
)
@click.option(
    "--validate-only", is_flag=True, default=False,
    help="Run validation only (assumes validation_data.parquet exists)."
)
def main(
    seasons: str,
    tier: int,
    recalibrate: bool,
    alpha: float | None,
    retrain: bool,
    retrain_xyac: bool,
    force_download: bool,
    validate: bool,
    validate_only: bool,
) -> None:
    """Run the Gridiron Metrics pipeline."""

    # Handle --validate-only mode
    if validate_only:
        _run_validate_only()
        return

    season_list = parse_seasons(seasons)
    print(f"\n{'#'*60}")
    print(f"  GRIDIRON METRICS PIPELINE")
    print(f"  Seasons: {season_list}")
    print(f"  Tier: {tier}")
    if validate:
        print(f"  Validation: ENABLED")
    print(f"{'#'*60}\n")

    # Load configs
    data_cfg = load_data_config()
    pipeline_cfg = load_pipeline_config()
    weights_cfg = load_weights_config()

    # Override seasons from CLI
    data_cfg = data_cfg.__class__(
        seasons=season_list,
        cache_dir=data_cfg.cache_dir,
        processed_dir=data_cfg.processed_dir,
        fmt=data_cfg.fmt,
        season_types=data_cfg.season_types,
    )

    # Also update calibration seasons to match
    cal_cfg = weights_cfg.calibration.__class__(
        calibration_seasons=season_list,
        min_bucket_sample=weights_cfg.calibration.min_bucket_sample,
    )
    weights_cfg = weights_cfg.__class__(
        calibration=cal_cfg,
        normalization=weights_cfg.normalization,
        buckets=weights_cfg.buckets,
        yoy_shift_threshold=weights_cfg.yoy_shift_threshold,
        weights_dir=weights_cfg.weights_dir,
    )

    # Variables to pass to validation and Tier 3
    filtered_df = None
    weight_table = None
    model_artifact = None
    model_cfg = None
    cqb_cfg = None
    xyac_artifact = None
    cqb_lb = None
    pass_lb = None

    # -- Step 1: Ingest --
    print("\n-- STEP 1: DATA INGEST --")
    raw_df = ingest(data_cfg, force=force_download)

    # -- Step 2: Clean --
    print("\n-- STEP 2: CLEANING --")
    cleaned_df = clean_and_save(raw_df, pipeline_cfg, data_cfg)

    # -- Step 3: Bucketing --
    print("\n-- STEP 3: PLAY CLASSIFICATION --")
    bucketed_df = classify_all_plays(cleaned_df, weights_cfg.buckets)

    # -- Step 4: Feature Engineering --
    print("\n-- STEP 4: FEATURE ENGINEERING --")
    featured_df = engineer_features(bucketed_df, pipeline_cfg)

    if tier >= 1:
        # -- Step 5: Weight Calibration --
        print("\n-- STEP 5: WEIGHT CALIBRATION --")
        root = project_root()
        weight_path = root / weights_cfg.weights_dir / "weights_calibrated.parquet"

        if weight_path.exists() and not recalibrate:
            print(f"Loading existing weights from {weight_path}")
            weight_table = read_parquet(weight_path)
        else:
            # Calibrate on ALL plays (including garbage time) per design doc
            weight_table = calibrate_weights(featured_df, weights_cfg)
            weight_table = normalize_weights(weight_table, featured_df, weights_cfg)
            save_weight_table(weight_table, weights_cfg)

        # -- Step 6: Compute wPV --
        print("\n-- STEP 6: COMPUTE wPV --")
        # Apply filters (garbage time exclusion) for metric computation
        filtered_df = apply_metric_filters(featured_df, pipeline_cfg)

        # Compute per-season leaderboards for the latest season
        latest_season = max(season_list)
        pass_lb, rush_lb = compute_all_wpv(
            filtered_df, weight_table, pipeline_cfg, season=latest_season
        )

        # -- Step 7: Export --
        print("\n-- STEP 7: EXPORT LEADERBOARDS --")
        export_passing_leaderboard(pass_lb, season=latest_season)
        export_rushing_leaderboard(rush_lb, season=latest_season)

        # Print top-10 to console
        print_top_n(
            pass_lb, "wpv_pass", "wpv_pass_plus",
            f"wPV+ PASSING — {latest_season}", n=10
        )
        print_top_n(
            rush_lb, "wpv_rush", "wpv_rush_plus",
            f"wPV+ RUSHING — {latest_season}", n=10
        )

    if tier >= 2:
        # -- Tier 2: cQB Pipeline --
        print("\n" + "=" * 60)
        print("  TIER 2: cQB (Context-Free QB Index)")
        print("=" * 60)

        model_cfg = load_model_config()
        cqb_cfg = load_cqb_config()

        # Step T2.1: Train or load CPOE model
        print("\n-- STEP T2.1: CPOE MODEL --")
        from src.tier2.cpoe_model import (
            train_cpoe_model,
            save_cpoe_model,
            load_cpoe_model,
            compare_cpoe_to_nflverse,
        )

        cpoe_model_path = root / model_cfg.model_path
        if cpoe_model_path.exists() and not retrain:
            print(f"Loading cached CPOE model from {cpoe_model_path}")
            model_artifact = load_cpoe_model(model_cfg)
        else:
            print("Training CPOE model...")
            # Train on all data (the model handles holdout internally)
            train_result = train_cpoe_model(featured_df, model_cfg)
            save_cpoe_model(train_result, model_cfg)
            model_artifact = {
                "model": train_result["model"],
                "encoder": train_result["encoder"],
                "model_type": train_result["model_type"],
            }

            # Print training results
            holdout = train_result.get("holdout_metrics", {})
            cv = train_result.get("cv_metrics", {})
            print(f"  Model type: {train_result['model_type']}")
            if cv:
                print(f"  CV Brier: {cv.get('brier_score', 'N/A'):.4f}, "
                      f"CV AUC: {cv.get('auc', 'N/A'):.4f}")
            if holdout:
                print(f"  Holdout Brier: {holdout.get('brier_score', 'N/A'):.4f}, "
                      f"Holdout AUC: {holdout.get('auc', 'N/A'):.4f}")

        # Step T2.1b: Train or load xYAC model (if partial YAC method configured)
        xyac_artifact = None
        if cqb_cfg.yac_method == "partial":
            print("\n-- STEP T2.1b: xYAC MODEL --")
            from src.tier2.yac_strip import (
                train_xyac_model,
                save_xyac_model,
                load_xyac_model,
            )

            xyac_model_path = root / cqb_cfg.xyac.model_path
            if xyac_model_path.exists() and not retrain_xyac:
                print(f"Loading cached xYAC model from {xyac_model_path}")
                xyac_artifact = load_xyac_model(cqb_cfg.xyac)
            else:
                print("Training xYAC model...")
                xyac_result = train_xyac_model(featured_df, cqb_cfg.xyac)
                save_xyac_model(xyac_result, cqb_cfg.xyac)
                xyac_artifact = {
                    "model": xyac_result["model"],
                    "encoder": xyac_result["encoder"],
                    "features": xyac_result["features"],
                }

                # Print training results
                cv = xyac_result.get("cv_metrics", {})
                holdout = xyac_result.get("holdout_metrics", {})
                print(f"  xYAC model type: ridge (alpha={cqb_cfg.xyac.alpha})")
                if cv:
                    print(f"  CV R2: {cv.get('r2_mean', 'N/A'):.4f} +/- {cv.get('r2_std', 'N/A'):.4f}, "
                          f"CV MAE: {cv.get('mae_mean', 'N/A'):.2f}")
                if holdout:
                    print(f"  Holdout R2: {holdout.get('r2', 'N/A'):.4f}, "
                          f"Holdout MAE: {holdout.get('mae', 'N/A'):.2f}")

        # Step T2.2: Run Tier 2 pipeline (v2 by default)
        print("\n-- STEP T2.2: cQB ASSEMBLY --")
        from src.tier2.compute_cqb import run_tier2_pipeline

        cqb_lb = run_tier2_pipeline(
            plays=filtered_df,
            weight_table=weight_table,
            model_artifact=model_artifact,
            model_cfg=model_cfg,
            cqb_cfg=cqb_cfg,
            bucket_cfg=weights_cfg.buckets,
            season=latest_season,
            xyac_artifact=xyac_artifact,
        )

        # Step T2.2b: Also compute v1 for comparison
        print("\n-- STEP T2.2b: cQB v1 (for comparison) --")
        from src.utils.config import CQBConfig
        cqb_cfg_v1 = CQBConfig(
            cpoe_weight=cqb_cfg.cpoe_weight,
            exclude_screens=cqb_cfg.exclude_screens,
            exclude_garbage_time=cqb_cfg.exclude_garbage_time,
            min_dropbacks=cqb_cfg.min_dropbacks,
            yac_method="full",
            pressure_adjustment=True,
            formula_version="v1",
            sack_penalty_weight=cqb_cfg.sack_penalty_weight,
            int_penalty_weight=cqb_cfg.int_penalty_weight,
            pressure_shrinkage_k=cqb_cfg.pressure_shrinkage_k,
            min_pressured_dropbacks=cqb_cfg.min_pressured_dropbacks,
            xyac=cqb_cfg.xyac,
        )

        cqb_lb_v1 = run_tier2_pipeline(
            plays=filtered_df,
            weight_table=weight_table,
            model_artifact=model_artifact,
            model_cfg=model_cfg,
            cqb_cfg=cqb_cfg_v1,
            bucket_cfg=weights_cfg.buckets,
            season=latest_season,
            xyac_artifact=None,  # v1 uses full strip, no xYAC needed
        )

        # Step T2.3: Compare CPOE to nflverse
        print("\n-- STEP T2.3: CPOE VALIDATION --")
        from src.tier2.cpoe_model import compute_play_cpoe
        # Compute CPOE on filtered data for comparison
        cpoe_df = compute_play_cpoe(filtered_df, model_artifact, model_cfg.features)
        corr = compare_cpoe_to_nflverse(cpoe_df, min_dropbacks=cqb_cfg.min_dropbacks)
        print(f"  CPOE correlation with nflverse: r = {corr:.4f}")

        # Step T2.4: Export cQB leaderboards
        print("\n-- STEP T2.4: EXPORT cQB LEADERBOARDS --")
        if len(cqb_lb) > 0:
            export_cqb_leaderboard(cqb_lb, season=latest_season)
            print_cqb_top_n(cqb_lb, f"cQB — {latest_season}", n=10)
            print_cqb_vs_wpv_comparison(cqb_lb, pass_lb, n=10)
        else:
            print("  No qualifying QBs for cQB v2 leaderboard.")

        # Step T2.5: Print v1 vs v2 comparison
        if len(cqb_lb) > 0 and len(cqb_lb_v1) > 0:
            print("\n-- STEP T2.5: cQB v1 vs v2 COMPARISON --")
            print_cqb_v1_vs_v2_comparison(cqb_lb_v1, cqb_lb, n=10)

    if tier >= 3:
        # -- Tier 3: WINS (Wins over Individual at Nexus of Schedule) --
        print("\n" + "=" * 60)
        print("  TIER 3: WINS (Opponent-Adjusted WAR)")
        print("=" * 60)

        from src.tier3.opponent_adjust import (
            fit_opponent_model_ridge,
            fit_opponent_model_iterative,
            compute_adjusted_cqb,
            compute_avg_defense_faced,
            save_opponent_adjusted_qbs,
            save_defense_ratings,
            save_model_diagnostics,
            build_defense_leaderboard,
        )
        from src.tier3.replacement_level import (
            compute_replacement_level,
            save_replacement_level,
        )
        from src.tier3.compute_wins import (
            derive_points_per_win_empirical,
            compute_league_avg_points_per_dropback,
            compute_wins,
            build_season_leaderboard,
            build_career_leaderboard,
            save_season_leaderboard,
            save_career_leaderboard,
            save_defense_leaderboard,
            print_wins_top_n,
            print_adjustment_movers,
        )

        tier3_cfg = load_tier3_config()
        oa_cfg = tier3_cfg.opponent_adjustment
        rl_cfg = tier3_cfg.replacement_level
        wins_cfg = tier3_cfg.wins

        # Override alpha from CLI if provided
        ridge_alpha = alpha if alpha is not None else oa_cfg.alpha

        weight_lookup = dict(zip(weight_table["bucket"], weight_table["weight_normalized"]))

        # Tier 2 must have been run (need cqb_lb, model artifacts)
        if cqb_lb is None or len(cqb_lb) == 0:
            print("  ERROR: Tier 2 cQB leaderboard not available. Tier 3 requires --tier 3 (runs all tiers).")
        else:
            # Step T3.1: Fit opponent model per season
            print(f"\n-- STEP T3.1: OPPONENT ADJUSTMENT (alpha={ridge_alpha}) --")

            all_season_lbs = []
            all_cqb_for_replacement = []

            for season in season_list:
                print(f"\n  --- Season {season} ---")
                season_plays = filtered_df[filtered_df[COL.SEASON] == season]
                if len(season_plays) == 0:
                    print(f"  No plays for {season}, skipping")
                    continue

                # Run Tier 2 for this season to get per-season cQB
                from src.tier2.compute_cqb import run_tier2_pipeline
                season_cqb = run_tier2_pipeline(
                    plays=filtered_df,
                    weight_table=weight_table,
                    model_artifact=model_artifact,
                    model_cfg=model_cfg,
                    cqb_cfg=cqb_cfg,
                    bucket_cfg=weights_cfg.buckets,
                    season=season,
                    xyac_artifact=xyac_artifact,
                )

                if len(season_cqb) == 0:
                    print(f"  No qualifying QBs for {season}")
                    continue

                # Collect for replacement level (need all seasons)
                season_cqb["season"] = season
                all_cqb_for_replacement.append(season_cqb)

                # Fit opponent model
                if oa_cfg.method == "ridge":
                    model_result = fit_opponent_model_ridge(
                        plays=season_plays,
                        weight_lookup=weight_lookup,
                        alpha=ridge_alpha,
                        min_plays_per_qb=oa_cfg.min_plays_per_qb,
                        min_plays_per_defense=oa_cfg.min_plays_per_defense,
                        include_home=oa_cfg.include_home_advantage,
                    )
                else:
                    model_result = fit_opponent_model_iterative(
                        plays=season_plays,
                        weight_lookup=weight_lookup,
                        min_plays_per_qb=oa_cfg.min_plays_per_qb,
                    )

                if not model_result:
                    print(f"  Opponent model failed for {season}")
                    continue

                diag = model_result.get("diagnostics", {})
                print(f"  Model: R²={diag.get('r_squared', 'N/A')}, "
                      f"home_adv={model_result.get('home_advantage', 0):.4f}, "
                      f"{diag.get('n_qbs', 0)} QBs, {diag.get('n_defenses', 0)} DEFs")

                # Compute adjusted cQB
                adj_cqb = compute_adjusted_cqb(
                    model_result, season_cqb, cpoe_weight=cqb_cfg.cpoe_weight,
                )

                # Compute avg defense faced
                def_faced = compute_avg_defense_faced(
                    season_plays, model_result["def_ratings"],
                    min_plays_per_qb=oa_cfg.min_plays_per_qb,
                )

                if len(adj_cqb) > 0 and len(def_faced) > 0:
                    adj_cqb = adj_cqb.merge(def_faced, on="player_id", how="left")

                # Save per-season outputs
                save_opponent_adjusted_qbs(adj_cqb, def_faced, season)
                save_defense_ratings(model_result["def_ratings"], season_plays, season)
                save_model_diagnostics(diag, season)

                # Build defense leaderboard
                def_lb = build_defense_leaderboard(
                    model_result["def_ratings"], season_plays, season_cqb, season,
                )
                save_defense_leaderboard(def_lb, season)

                # Store adj_cqb for WINS calculation (done after replacement level)
                adj_cqb["_season"] = season
                adj_cqb["_model_result"] = [model_result] * len(adj_cqb)
                all_season_lbs.append((season, adj_cqb, season_plays, model_result))

            # Step T3.2: Replacement level calibration
            print(f"\n-- STEP T3.2: REPLACEMENT LEVEL --")
            if all_cqb_for_replacement:
                all_cqb_df = pd.concat(all_cqb_for_replacement, ignore_index=True)

                # Add wPV+ if available (for replacement wPV+)
                # Compute wPV+ across all seasons for replacement QBs
                pass_all = []
                for season in season_list:
                    s_pass, _ = compute_all_wpv(
                        filtered_df, weight_table, pipeline_cfg, season=season
                    )
                    if len(s_pass) > 0:
                        s_pass["season"] = season
                        pass_all.append(s_pass[["player_id", "season", "wpv_pass_plus"]].rename(
                            columns={"wpv_pass_plus": "wpv_plus"}
                        ))

                if pass_all:
                    wpv_df = pd.concat(pass_all, ignore_index=True)
                    all_cqb_df = all_cqb_df.merge(
                        wpv_df, on=["player_id", "season"], how="left"
                    )

                repl_result = compute_replacement_level(
                    cqb_data=all_cqb_df,
                    method=rl_cfg.method,
                    max_dropbacks=rl_cfg.max_dropbacks,
                    min_dropbacks=rl_cfg.min_dropbacks,
                    pool_across_seasons=rl_cfg.pool_across_seasons,
                )
                save_replacement_level(repl_result)
                replacement_cqb = repl_result["replacement_cqb"]
                print(f"  Replacement cQB: {replacement_cqb:.1f} "
                      f"(std={repl_result['replacement_cqb_std']:.1f}, "
                      f"n={repl_result['n_replacement_seasons']})")
            else:
                replacement_cqb = 85.0
                print(f"  No data for replacement calibration, using default: {replacement_cqb}")

            # Step T3.3: Points per marginal win
            print(f"\n-- STEP T3.3: POINTS PER MARGINAL WIN --")
            if wins_cfg.derive_empirically:
                ppw_result = derive_points_per_win_empirical(
                    seasons=wins_cfg.empirical_seasons,
                    default_value=wins_cfg.points_per_marginal_win,
                    max_deviation=wins_cfg.max_deviation_from_default,
                )
                points_per_win = ppw_result["points_per_win"]
                print(f"  Points per win: {points_per_win:.2f} "
                      f"(source={ppw_result.get('source', 'N/A')}, "
                      f"R²={ppw_result.get('r_squared', 'N/A')})")
                if ppw_result.get("flagged"):
                    print(f"  WARNING: Deviates {ppw_result.get('deviation_from_default', 0):.1%} "
                          f"from default {wins_cfg.points_per_marginal_win}")
            else:
                points_per_win = wins_cfg.points_per_marginal_win
                print(f"  Using configured points per win: {points_per_win}")

            # Step T3.4: Compute WINS per season
            print(f"\n-- STEP T3.4: COMPUTE WINS --")
            final_season_lbs = []

            for season, adj_cqb, season_plays, model_result in all_season_lbs:
                # Clean up temp columns
                adj_cqb_clean = adj_cqb.drop(columns=["_season", "_model_result"], errors="ignore")

                # League avg points per dropback for this season
                league_avg_ppd = compute_league_avg_points_per_dropback(
                    season_plays, weight_lookup,
                )

                # Compute WINS
                wins_df = compute_wins(
                    adjusted_cqb_df=adj_cqb_clean,
                    replacement_cqb=replacement_cqb,
                    league_avg_ppd=league_avg_ppd,
                    points_per_win=points_per_win,
                )

                if len(wins_df) == 0:
                    continue

                # Build and save leaderboard
                lb = build_season_leaderboard(wins_df, season)
                save_season_leaderboard(lb, season)
                final_season_lbs.append(lb)

                print(f"  {season}: {len(lb)} QBs, "
                      f"WINS range [{lb['wins'].min():.2f}, {lb['wins'].max():.2f}]")

            # Step T3.5: Career WINS
            print(f"\n-- STEP T3.5: CAREER WINS --")
            if final_season_lbs:
                career_lb = build_career_leaderboard(final_season_lbs)
                save_career_leaderboard(career_lb)
                print(f"  Career leaderboard: {len(career_lb)} QBs")
            else:
                career_lb = pd.DataFrame()

            # Console output
            if final_season_lbs:
                latest_lb = [lb for lb in final_season_lbs if lb["season"].iloc[0] == latest_season]
                if latest_lb:
                    print_wins_top_n(latest_lb[0], latest_season, n=10)
                    print_adjustment_movers(latest_lb[0], n=5)

                print(f"\n  Replacement level: {replacement_cqb:.1f}")
                print(f"  Points per win: {points_per_win:.2f}")

            # Step T3.6: Tier 3 validation checks
            print(f"\n-- STEP T3.6: TIER 3 VALIDATION CHECKS --")
            try:
                from src.validation.tier3_checks import run_tier3_checks
                t3_checks = run_tier3_checks(
                    final_season_lbs, all_season_lbs, season_list,
                )
            except Exception as e:
                print(f"  Tier 3 validation checks failed: {e}")

    # -- Validation --
    if validate and filtered_df is not None and weight_table is not None:
        val_cfg = load_validation_config()
        # Override validation seasons to match pipeline seasons
        val_cfg = val_cfg.__class__(
            seasons=season_list,
            min_dropbacks_full=val_cfg.min_dropbacks_full,
            min_dropbacks_half=val_cfg.min_dropbacks_half,
            first_half_max_week=val_cfg.first_half_max_week,
            output_dir=val_cfg.output_dir,
            split_half=val_cfg.split_half,
            yoy=val_cfg.yoy,
            discrimination_thresholds=val_cfg.discrimination_thresholds,
            replacement_min_dropbacks=val_cfg.replacement_min_dropbacks,
            elite_top_passer_rating=val_cfg.elite_top_passer_rating,
            elite_top_passing_yards=val_cfg.elite_top_passing_yards,
            plots=val_cfg.plots,
        )

        run_validation_harness(
            filtered_df=filtered_df,
            weight_table=weight_table,
            model_artifact=model_artifact,
            model_cfg=model_cfg,
            cqb_cfg=cqb_cfg,
            bucket_cfg=weights_cfg.buckets,
            pipeline_cfg=pipeline_cfg,
            val_cfg=val_cfg,
            xyac_artifact=xyac_artifact,
        )

    print("\nPipeline complete.")


def _run_validate_only() -> None:
    """Run validation from cached validation_data.parquet."""
    val_cfg = load_validation_config()
    root = project_root()
    val_data_path = root / val_cfg.output_dir / "validation_data.parquet"

    if not val_data_path.exists():
        print(f"ERROR: {val_data_path} not found.")
        print("Run with --tier 2 --validate first to generate validation data.")
        sys.exit(1)

    print(f"\n{'#'*60}")
    print(f"  VALIDATION ONLY MODE")
    print(f"  Data: {val_data_path}")
    print(f"{'#'*60}\n")

    val_data = read_parquet(val_data_path)
    print(f"  Loaded {len(val_data)} validation records")

    from src.validation.split_half import run_split_half
    from src.validation.year_over_year import run_year_over_year
    from src.validation.predictive import run_predictive
    from src.validation.discrimination import run_discrimination
    from src.validation.leaderboards import run_leaderboards
    from src.validation.report import generate_report, print_console_summary

    print("\n-- SPLIT-HALF STABILITY --")
    run_split_half(val_data, val_cfg)

    print("\n-- YEAR-OVER-YEAR PERSISTENCE --")
    run_year_over_year(val_data, val_cfg)

    print("\n-- PREDICTIVE REGRESSION --")
    run_predictive(val_data, val_cfg)

    print("\n-- DISCRIMINATION --")
    run_discrimination(val_data, val_cfg)

    print("\n-- LEADERBOARDS --")
    run_leaderboards(val_data, val_cfg)

    print("\n-- GENERATE REPORT --")
    generate_report(val_cfg)
    print(f"  Report -> {root / val_cfg.output_dir / 'VALIDATION_REPORT.md'}")

    print_console_summary(val_cfg)
    print("\nValidation complete.")


if __name__ == "__main__":
    main()
