"""YAC stripping — re-bucket completions by air yards instead of total yards.

Supports three modes (configured via cqb.yac_method):
  - "full": Strip 100% of YAC. QB credited for air yards only.
  - "partial": Strip only YAC above expectation. QB credited for air_yards + xYAC.
  - "none": No YAC stripping (use original outcome buckets).

The partial mode uses an Expected YAC (xYAC) ridge regression model trained on
throw characteristics (air yards, pass location, down, ydstogo, shotgun).
Analogous to xBA in baseball — the QB gets credit for the quality of the throw,
not for what the receiver did after catching it.
"""

from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.preprocessing import OneHotEncoder

from src.data.schema import COL, DCOL
from src.utils.config import BucketConfig, CQBConfig, XYACConfig, project_root
from src.utils.constants import OutcomeBucket, PlayType

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# xYAC Model: Expected Yards After Catch
# ---------------------------------------------------------------------------

def _prepare_xyac_features(
    df: pd.DataFrame,
    features: list[str],
    encoder: OneHotEncoder | None = None,
    fit_encoder: bool = False,
) -> tuple[np.ndarray, OneHotEncoder]:
    """Prepare feature matrix for the xYAC model.

    Args:
        df: Play-level DataFrame (completions only).
        features: List of feature names from config.
        encoder: Pre-fit OneHotEncoder, or None to create one.
        fit_encoder: If True, fit the encoder on this data.

    Returns:
        (X, encoder) — feature matrix and the encoder.
    """
    numeric_cols = []
    categorical_cols = []

    for feat in features:
        if feat in ("air_yards", "air_yards_squared", "ydstogo"):
            numeric_cols.append(feat)
        elif feat in ("pass_location", "down"):
            categorical_cols.append(feat)
        elif feat == "shotgun":
            numeric_cols.append(feat)

    # Build numeric matrix
    numeric_data = []
    for col in numeric_cols:
        if col == "air_yards":
            numeric_data.append(df[COL.AIR_YARDS].values.astype(float))
        elif col == "air_yards_squared":
            numeric_data.append((df[COL.AIR_YARDS].values.astype(float)) ** 2)
        elif col == "ydstogo":
            numeric_data.append(df[COL.YDSTOGO].fillna(10).values.astype(float))
        elif col == "shotgun":
            # nflverse field: shotgun
            if "shotgun" in df.columns:
                numeric_data.append(df["shotgun"].fillna(0).values.astype(float))
            else:
                numeric_data.append(np.zeros(len(df)))

    X_numeric = np.column_stack(numeric_data) if numeric_data else np.empty((len(df), 0))

    # Build categorical matrix
    if categorical_cols:
        cat_data = pd.DataFrame()
        for col in categorical_cols:
            if col == "pass_location":
                cat_data["pass_location"] = df[COL.PASS_LOCATION].fillna("middle")
            elif col == "down":
                cat_data["down"] = df[COL.DOWN].fillna(1).astype(int).astype(str)

        if encoder is None:
            encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")

        if fit_encoder:
            X_cat = encoder.fit_transform(cat_data)
        else:
            X_cat = encoder.transform(cat_data)

        X = np.hstack([X_numeric, X_cat])
    else:
        if encoder is None:
            encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        X = X_numeric

    return X, encoder


def train_xyac_model(
    plays: pd.DataFrame,
    xyac_cfg: XYACConfig,
) -> dict:
    """Train an Expected YAC ridge regression model.

    Predicts yards_after_catch on completed passes using throw characteristics.
    Screens (air_yards <= 0) are excluded from training.

    Args:
        plays: Feature-engineered play-level DataFrame (all seasons).
        xyac_cfg: xYAC model configuration.

    Returns:
        Dict with model, encoder, holdout_metrics, cv_metrics.
    """
    # Filter to completions with valid data
    df = plays[
        (plays[COL.PLAY_TYPE] == PlayType.PASS)
        & (plays[COL.COMPLETE_PASS] == 1)
        & (plays[COL.SACK] != 1)
        & (plays[COL.YARDS_AFTER_CATCH].notna())
        & (plays[COL.AIR_YARDS].notna())
        & (plays[COL.AIR_YARDS] > 0)  # Exclude screens
    ].copy()

    logger.info(f"xYAC training data: {len(df):,} completions (screens excluded)")

    if len(df) == 0:
        raise ValueError("No valid training data for xYAC model")

    y = df[COL.YARDS_AFTER_CATCH].values.astype(float)

    # Holdout: most recent season
    seasons = sorted(df[COL.SEASON].unique())
    holdout_season = seasons[-1]
    train_mask = df[COL.SEASON] != holdout_season
    holdout_mask = df[COL.SEASON] == holdout_season

    df_train = df[train_mask]
    df_holdout = df[holdout_mask]
    y_train = y[train_mask.values]
    y_holdout = y[holdout_mask.values]

    logger.info(
        f"xYAC split: {len(df_train):,} train, {len(df_holdout):,} holdout "
        f"(season {holdout_season})"
    )

    # Prepare features and fit encoder
    X_train, encoder = _prepare_xyac_features(
        df_train, xyac_cfg.features, fit_encoder=True
    )
    X_holdout, _ = _prepare_xyac_features(
        df_holdout, xyac_cfg.features, encoder=encoder
    )

    # 5-fold CV on training data
    kf = KFold(n_splits=xyac_cfg.cv_folds, shuffle=True, random_state=42)
    cv_r2s = []
    cv_maes = []

    for fold_train_idx, fold_val_idx in kf.split(X_train):
        fold_model = Ridge(alpha=xyac_cfg.alpha)
        fold_model.fit(X_train[fold_train_idx], y_train[fold_train_idx])
        fold_preds = fold_model.predict(X_train[fold_val_idx])
        cv_r2s.append(r2_score(y_train[fold_val_idx], fold_preds))
        cv_maes.append(mean_absolute_error(y_train[fold_val_idx], fold_preds))

    cv_metrics = {
        "r2_mean": float(np.mean(cv_r2s)),
        "r2_std": float(np.std(cv_r2s)),
        "mae_mean": float(np.mean(cv_maes)),
        "mae_std": float(np.std(cv_maes)),
    }

    # Train final model on all training data
    model = Ridge(alpha=xyac_cfg.alpha)
    model.fit(X_train, y_train)

    # Evaluate on holdout
    holdout_preds = model.predict(X_holdout)
    holdout_metrics = {
        "r2": float(r2_score(y_holdout, holdout_preds)),
        "mae": float(mean_absolute_error(y_holdout, holdout_preds)),
        "holdout_season": int(holdout_season),
        "n_train": int(len(df_train)),
        "n_holdout": int(len(df_holdout)),
    }

    logger.info(
        f"xYAC model trained: CV R²={cv_metrics['r2_mean']:.4f}±{cv_metrics['r2_std']:.4f}, "
        f"Holdout R²={holdout_metrics['r2']:.4f}, MAE={holdout_metrics['mae']:.2f}"
    )

    return {
        "model": model,
        "encoder": encoder,
        "cv_metrics": cv_metrics,
        "holdout_metrics": holdout_metrics,
        "features": xyac_cfg.features,
    }


def save_xyac_model(result: dict, xyac_cfg: XYACConfig) -> None:
    """Save trained xYAC model and evaluation metrics."""
    root = project_root()

    model_path = root / xyac_cfg.model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with open(model_path, "wb") as f:
        pickle.dump({
            "model": result["model"],
            "encoder": result["encoder"],
            "features": result["features"],
        }, f)

    eval_path = root / xyac_cfg.eval_path
    eval_path.parent.mkdir(parents=True, exist_ok=True)
    with open(eval_path, "w") as f:
        json.dump({
            "cv_metrics": result["cv_metrics"],
            "holdout_metrics": result["holdout_metrics"],
        }, f, indent=2)

    logger.info(f"xYAC model saved → {model_path}")
    logger.info(f"xYAC eval saved → {eval_path}")


def load_xyac_model(xyac_cfg: XYACConfig) -> dict:
    """Load a previously trained xYAC model."""
    root = project_root()
    model_path = root / xyac_cfg.model_path

    with open(model_path, "rb") as f:
        artifact = pickle.load(f)

    logger.info(f"xYAC model loaded from {model_path}")
    return artifact


def predict_expected_yac(
    plays: pd.DataFrame,
    xyac_artifact: dict,
) -> pd.DataFrame:
    """Predict expected YAC for each completion and compute qb_credited_yards.

    Args:
        plays: Play-level DataFrame.
        xyac_artifact: Dict with model, encoder, features.

    Returns:
        DataFrame with expected_yac and qb_credited_yards columns added.
    """
    df = plays.copy()
    df[DCOL.EXPECTED_YAC] = np.nan
    df[DCOL.QB_CREDITED_YARDS] = np.nan

    # Identify completions to predict (exclude screens: air_yards > 0)
    is_completion = (
        (df[COL.PLAY_TYPE] == PlayType.PASS)
        & (df[COL.COMPLETE_PASS] == 1)
        & (df[COL.SACK] != 1)
        & (df[COL.AIR_YARDS].notna())
        & (df[COL.AIR_YARDS] > 0)
    )

    if is_completion.sum() == 0:
        return df

    comp_df = df.loc[is_completion]
    X, _ = _prepare_xyac_features(
        comp_df, xyac_artifact["features"], encoder=xyac_artifact["encoder"]
    )

    preds = xyac_artifact["model"].predict(X)
    # Clamp expected YAC to non-negative
    preds = np.maximum(preds, 0.0)

    df.loc[is_completion, DCOL.EXPECTED_YAC] = preds
    df.loc[is_completion, DCOL.QB_CREDITED_YARDS] = (
        df.loc[is_completion, COL.AIR_YARDS].values + preds
    )

    logger.info(
        f"xYAC predictions: {is_completion.sum():,} completions, "
        f"mean expected YAC={preds.mean():.2f}, "
        f"mean QB-credited yards={df.loc[is_completion, DCOL.QB_CREDITED_YARDS].mean():.2f}"
    )

    return df


# ---------------------------------------------------------------------------
# Re-classification helpers
# ---------------------------------------------------------------------------

def _reclassify_completion_by_yards(
    row: pd.Series,
    bucket_cfg: BucketConfig,
    yard_col: str,
) -> str:
    """Re-classify a single completion using a specified yardage column.

    Args:
        row: A single play row (must be a completion).
        bucket_cfg: Bucket boundary config.
        yard_col: Column name to use for yardage (air_yards_value or qb_credited_yards).

    Returns:
        The new outcome bucket string.
    """
    yds = row.get(yard_col)

    # If yardage is NaN, fall back to original bucket
    if yds is None or (isinstance(yds, float) and np.isnan(yds)):
        return row[DCOL.OUTCOME_BUCKET]

    # TD classification
    if row.get(COL.TOUCHDOWN, 0) == 1:
        if yds >= bucket_cfg.td_deep_min:
            return OutcomeBucket.TD_DEEP
        return OutcomeBucket.TD_SHORT

    # Completion depth
    if yds <= bucket_cfg.short_comp_max:
        return OutcomeBucket.SHORT_COMP
    if yds <= bucket_cfg.med_comp_max:
        return OutcomeBucket.MED_COMP
    return OutcomeBucket.DEEP_COMP


def _reclassify_completion_by_air_yards(
    row: pd.Series,
    bucket_cfg: BucketConfig,
) -> str:
    """Re-classify a single completion using air_yards_value (full strip)."""
    return _reclassify_completion_by_yards(row, bucket_cfg, DCOL.AIR_YARDS_VALUE)


# ---------------------------------------------------------------------------
# YAC stripping functions
# ---------------------------------------------------------------------------

def strip_yac_full(
    plays: pd.DataFrame,
    bucket_cfg: BucketConfig,
    cqb_cfg: CQBConfig,
) -> pd.DataFrame:
    """Re-bucket completions by air yards, stripping 100% of YAC (v1 behavior).

    Args:
        plays: Feature-engineered play-level DataFrame.
        bucket_cfg: Bucket boundary config (from weights_config).
        cqb_cfg: cQB config with screen exclusion settings.

    Returns:
        DataFrame with outcome_bucket_air column added.
    """
    df = plays.copy()

    # Start with original buckets
    df[DCOL.OUTCOME_BUCKET_AIR] = df[DCOL.OUTCOME_BUCKET]

    # Identify completions to reclassify
    is_completion = (
        (df[COL.PLAY_TYPE] == PlayType.PASS)
        & (df[COL.COMPLETE_PASS] == 1)
        & (df[COL.SACK] != 1)
    )

    n_completions = is_completion.sum()

    if n_completions > 0:
        df.loc[is_completion, DCOL.OUTCOME_BUCKET_AIR] = df.loc[is_completion].apply(
            lambda row: _reclassify_completion_by_air_yards(row, bucket_cfg),
            axis=1,
        )

    # Handle screen passes (air_yards <= 0)
    is_screen = df[DCOL.IS_SCREEN] == 1
    n_screens = is_screen.sum()

    if cqb_cfg.exclude_screens and n_screens > 0:
        df.loc[is_screen, DCOL.OUTCOME_BUCKET_AIR] = np.nan

    # Handle null air_yards_value
    null_air_val = (
        is_completion
        & df[DCOL.AIR_YARDS_VALUE].isna()
    )
    if null_air_val.sum() > 0:
        df.loc[null_air_val, DCOL.OUTCOME_BUCKET_AIR] = np.nan
        logger.info(f"Excluded {null_air_val.sum()} plays with null air_yards_value")

    # Log
    changed = (
        is_completion
        & (df[DCOL.OUTCOME_BUCKET_AIR] != df[DCOL.OUTCOME_BUCKET])
        & df[DCOL.OUTCOME_BUCKET_AIR].notna()
    )
    logger.info(
        f"YAC stripping (full): {n_completions:,} completions, "
        f"{changed.sum():,} reclassified, "
        f"{n_screens:,} screens {'excluded' if cqb_cfg.exclude_screens else 'kept'}"
    )

    return df


def strip_yac_partial(
    plays: pd.DataFrame,
    bucket_cfg: BucketConfig,
    cqb_cfg: CQBConfig,
    xyac_artifact: dict,
) -> pd.DataFrame:
    """Re-bucket completions using partial YAC credit (xYAC model).

    QB gets credit for air_yards + expected_yac. Only YAC above expectation
    is attributed to the receiver.

    Args:
        plays: Feature-engineered play-level DataFrame.
        bucket_cfg: Bucket boundary config.
        cqb_cfg: cQB config with screen exclusion settings.
        xyac_artifact: Trained xYAC model artifact.

    Returns:
        DataFrame with outcome_bucket_air column (based on qb_credited_yards).
    """
    # First predict expected YAC
    df = predict_expected_yac(plays, xyac_artifact)

    # Start with original buckets
    df[DCOL.OUTCOME_BUCKET_AIR] = df[DCOL.OUTCOME_BUCKET]

    # Identify completions to reclassify (non-screen)
    is_completion = (
        (df[COL.PLAY_TYPE] == PlayType.PASS)
        & (df[COL.COMPLETE_PASS] == 1)
        & (df[COL.SACK] != 1)
        & (df[COL.AIR_YARDS].notna())
        & (df[COL.AIR_YARDS] > 0)
    )

    n_completions = is_completion.sum()

    if n_completions > 0:
        df.loc[is_completion, DCOL.OUTCOME_BUCKET_AIR] = df.loc[is_completion].apply(
            lambda row: _reclassify_completion_by_yards(
                row, bucket_cfg, DCOL.QB_CREDITED_YARDS
            ),
            axis=1,
        )

    # Handle screen passes (air_yards <= 0)
    is_screen = df[DCOL.IS_SCREEN] == 1
    n_screens = is_screen.sum()

    if cqb_cfg.exclude_screens and n_screens > 0:
        df.loc[is_screen, DCOL.OUTCOME_BUCKET_AIR] = np.nan

    # Handle completions with null qb_credited_yards (e.g., null air_yards)
    null_credit = (
        is_completion
        & df[DCOL.QB_CREDITED_YARDS].isna()
    )
    if null_credit.sum() > 0:
        df.loc[null_credit, DCOL.OUTCOME_BUCKET_AIR] = np.nan
        logger.info(f"Excluded {null_credit.sum()} plays with null qb_credited_yards")

    # Log
    changed = (
        is_completion
        & (df[DCOL.OUTCOME_BUCKET_AIR] != df[DCOL.OUTCOME_BUCKET])
        & df[DCOL.OUTCOME_BUCKET_AIR].notna()
    )
    logger.info(
        f"YAC stripping (partial/xYAC): {n_completions:,} completions, "
        f"{changed.sum():,} reclassified, "
        f"{n_screens:,} screens {'excluded' if cqb_cfg.exclude_screens else 'kept'}"
    )

    return df


def strip_yac(
    plays: pd.DataFrame,
    bucket_cfg: BucketConfig,
    cqb_cfg: CQBConfig,
    xyac_artifact: dict | None = None,
) -> pd.DataFrame:
    """Re-bucket completions according to configured yac_method.

    Dispatches to strip_yac_full(), strip_yac_partial(), or no-op.

    Args:
        plays: Feature-engineered play-level DataFrame.
        bucket_cfg: Bucket boundary config.
        cqb_cfg: cQB config.
        xyac_artifact: Required when yac_method="partial".

    Returns:
        DataFrame with outcome_bucket_air column.
    """
    method = cqb_cfg.yac_method

    if method == "partial":
        if xyac_artifact is None:
            raise ValueError(
                "yac_method='partial' requires a trained xYAC model (xyac_artifact)"
            )
        return strip_yac_partial(plays, bucket_cfg, cqb_cfg, xyac_artifact)

    elif method == "full":
        return strip_yac_full(plays, bucket_cfg, cqb_cfg)

    elif method == "none":
        df = plays.copy()
        df[DCOL.OUTCOME_BUCKET_AIR] = df[DCOL.OUTCOME_BUCKET]
        # Still handle screen exclusion
        if cqb_cfg.exclude_screens:
            is_screen = df[DCOL.IS_SCREEN] == 1
            if is_screen.sum() > 0:
                df.loc[is_screen, DCOL.OUTCOME_BUCKET_AIR] = np.nan
        logger.info(f"YAC stripping: none (using original buckets)")
        return df

    else:
        raise ValueError(f"Unknown yac_method: {method!r}. Use 'partial', 'full', or 'none'.")


def compute_wpv_air(
    plays: pd.DataFrame,
    weight_lookup: dict[str, float],
    min_dropbacks: int = 100,
) -> pd.DataFrame:
    """Compute wPV_air per player using YAC-stripped buckets.

    Args:
        plays: DataFrame with outcome_bucket_air column.
        weight_lookup: Bucket -> normalized weight mapping.
        min_dropbacks: Minimum plays for inclusion.

    Returns:
        Player-level DataFrame with wpv_air values.
    """
    df = plays.copy()

    # Only include plays with valid air buckets (excludes screens, nulls)
    df = df[
        df[DCOL.OUTCOME_BUCKET_AIR].notna()
        & df[COL.PASSER_PLAYER_ID].notna()
    ].copy()

    # Map air buckets to weights
    df["play_weight_air"] = df[DCOL.OUTCOME_BUCKET_AIR].map(weight_lookup).fillna(0.0)

    # Aggregate per player-season
    agg = df.groupby([COL.PASSER_PLAYER_ID, COL.SEASON]).agg(
        player_name=(COL.PASSER_PLAYER_NAME, "first"),
        total_plays=(DCOL.OUTCOME_BUCKET_AIR, "count"),
        weighted_sum_air=("play_weight_air", "sum"),
    ).reset_index()

    agg = agg.rename(columns={COL.PASSER_PLAYER_ID: "player_id", COL.SEASON: "season"})
    agg["wpv_air"] = agg["weighted_sum_air"] / agg["total_plays"]

    # Filter by minimum dropbacks
    agg = agg[agg["total_plays"] >= min_dropbacks].copy()

    return agg.sort_values("wpv_air", ascending=False).reset_index(drop=True)
