"""Completion Probability & CPOE model — Tier 2 of Gridiron Metrics.

Trains a classifier to predict completion probability from situational
features that are NOT attributable to the QB. The residual
(actual − predicted) is CPOE — the QB's personal contribution to
completion outcomes.

Supports both logistic regression (baseline) and XGBoost classifiers.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder

from src.data.schema import COL, DCOL
from src.utils.config import ModelConfig, project_root
from src.utils.constants import PlayType

logger = logging.getLogger(__name__)

# Try to import xgboost; it may not be available on all systems
try:
    import xgboost as xgb

    _HAS_XGBOOST = True
except (ImportError, Exception):
    _HAS_XGBOOST = False
    logger.warning("XGBoost not available — falling back to logistic regression only")


# ---------------------------------------------------------------------------
# Feature preparation
# ---------------------------------------------------------------------------

# Categorical features that need one-hot encoding
_CATEGORICAL_FEATURES = {COL.PASS_LOCATION, COL.DOWN}

# Binary features used as-is
_BINARY_FEATURES = {DCOL.UNDER_PRESSURE, COL.QB_HIT, COL.IS_PLAY_ACTION}

# Numeric features used as-is
_NUMERIC_FEATURES = {COL.AIR_YARDS, DCOL.AIR_YARDS_SQUARED}


def prepare_training_data(
    plays: pd.DataFrame,
    features: list[str],
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Filter and prepare the training DataFrame for the CPOE model.

    Keeps only pass attempts where air_yards is not null and != 0 for sacks,
    excluding spikes, kneels, and plays with missing required features.

    Args:
        plays: Feature-engineered play-level DataFrame.
        features: List of feature names from config.

    Returns:
        Tuple of (filtered_plays, target_series, feature_matrix).
    """
    df = plays.copy()

    # Only pass plays (not runs, not scrambles treated as runs)
    df = df[df[COL.PLAY_TYPE] == PlayType.PASS].copy()

    # Exclude sacks — they aren't pass attempts for CPOE purposes
    df = df[df[COL.SACK] != 1].copy()

    # Exclude spikes and kneels
    df = df[df[COL.QB_SPIKE] != 1].copy()
    df = df[df[COL.QB_KNEEL] != 1].copy()

    # air_yards must be present
    df = df[df[COL.AIR_YARDS].notna()].copy()

    # Compute air_yards_squared
    df[DCOL.AIR_YARDS_SQUARED] = df[COL.AIR_YARDS] ** 2

    # Ensure is_play_action exists and fill NaN with 0
    if COL.IS_PLAY_ACTION not in df.columns:
        df[COL.IS_PLAY_ACTION] = 0
    df[COL.IS_PLAY_ACTION] = df[COL.IS_PLAY_ACTION].fillna(0).astype(int)

    # Ensure under_pressure exists
    if DCOL.UNDER_PRESSURE not in df.columns:
        df[DCOL.UNDER_PRESSURE] = (
            (df[COL.QB_HIT] == 1) | (df[COL.SACK] == 1)
        ).astype(int)

    # Fill NaN for binary features
    for col in [COL.QB_HIT, DCOL.UNDER_PRESSURE, COL.IS_PLAY_ACTION]:
        df[col] = df[col].fillna(0).astype(int)

    # pass_location: fill NaN with "middle" (consistent with clean.py)
    df[COL.PASS_LOCATION] = df[COL.PASS_LOCATION].fillna("middle")

    # down: fill NaN with 0 (shouldn't happen, but defensive)
    df[COL.DOWN] = df[COL.DOWN].fillna(0).astype(int)

    # Drop rows where any required feature is still NaN
    feature_cols = _resolve_feature_columns(features)
    df = df.dropna(subset=feature_cols)

    target = df[COL.COMPLETE_PASS].astype(int)

    return df, target, df[feature_cols]


def _resolve_feature_columns(features: list[str]) -> list[str]:
    """Map config feature names to actual DataFrame column names.

    Args:
        features: Feature names from config (e.g. 'air_yards', 'down').

    Returns:
        List of actual column names in the DataFrame.
    """
    col_map = {
        "air_yards": COL.AIR_YARDS,
        "air_yards_squared": DCOL.AIR_YARDS_SQUARED,
        "pass_location": COL.PASS_LOCATION,
        "under_pressure": DCOL.UNDER_PRESSURE,
        "qb_hit": COL.QB_HIT,
        "is_play_action": COL.IS_PLAY_ACTION,
        "down": COL.DOWN,
    }
    return [col_map.get(f, f) for f in features]


def _encode_features(
    X: pd.DataFrame,
    encoder: OneHotEncoder | None = None,
    fit: bool = False,
) -> tuple[np.ndarray, OneHotEncoder]:
    """One-hot encode categorical features and return a numeric matrix.

    Args:
        X: Raw feature DataFrame.
        encoder: Existing encoder (for transform-only). None to create new.
        fit: Whether to fit the encoder on this data.

    Returns:
        Tuple of (encoded_array, encoder).
    """
    cat_cols = [c for c in X.columns if c in _CATEGORICAL_FEATURES]
    num_cols = [c for c in X.columns if c not in _CATEGORICAL_FEATURES]

    if encoder is None:
        encoder = OneHotEncoder(
            sparse_output=False,
            handle_unknown="ignore",
            drop=None,
        )

    # Handle empty input (e.g. no holdout data)
    if len(X) == 0:
        return np.empty((0, 0)), encoder

    if cat_cols:
        if fit:
            cat_encoded = encoder.fit_transform(X[cat_cols].astype(str))
        else:
            cat_encoded = encoder.transform(X[cat_cols].astype(str))
        num_array = X[num_cols].values.astype(float)
        X_encoded = np.hstack([num_array, cat_encoded])
    else:
        X_encoded = X[num_cols].values.astype(float)

    return X_encoded, encoder


# ---------------------------------------------------------------------------
# Model training
# ---------------------------------------------------------------------------

def train_cpoe_model(
    plays: pd.DataFrame,
    config: ModelConfig,
) -> dict[str, Any]:
    """Train CPOE model with cross-validation and holdout evaluation.

    Args:
        plays: Feature-engineered play-level DataFrame (all seasons).
        config: Model configuration.

    Returns:
        Dictionary with keys: 'model', 'encoder', 'cv_metrics',
        'holdout_metrics', 'model_type', 'config'.
    """
    seed = config.random_seed
    np.random.seed(seed)

    features = config.features
    df, target, X_raw = prepare_training_data(plays, features)

    logger.info(f"CPOE training data: {len(df):,} pass attempts")

    # Split holdout: most recent season
    if config.holdout_latest_season:
        holdout_season = df[COL.SEASON].max()
        train_mask = df[COL.SEASON] != holdout_season
        holdout_mask = ~train_mask
        logger.info(
            f"Holdout season: {holdout_season} "
            f"({holdout_mask.sum():,} plays)"
        )
    else:
        # No holdout — use all data
        train_mask = pd.Series(True, index=df.index)
        holdout_mask = pd.Series(False, index=df.index)
        holdout_season = None

    X_train_raw = X_raw[train_mask]
    y_train = target[train_mask]
    X_holdout_raw = X_raw[holdout_mask]
    y_holdout = target[holdout_mask]

    # Encode features
    X_train, encoder = _encode_features(X_train_raw, fit=True)
    X_holdout, _ = _encode_features(X_holdout_raw, encoder=encoder, fit=False)

    # Train both models, pick the best one
    results = {}
    model_type = config.model_type

    # Always train logistic regression
    lr_result = _train_and_evaluate_logistic(
        X_train, y_train, X_holdout, y_holdout,
        config, seed,
    )
    results["logistic"] = lr_result

    # Train XGBoost if available and requested
    if _HAS_XGBOOST:
        xgb_result = _train_and_evaluate_xgboost(
            X_train, y_train, X_holdout, y_holdout,
            config, seed,
        )
        results["xgboost"] = xgb_result

    # Select best model by holdout Brier score
    if len(X_holdout) > 0:
        best_type = model_type
        if model_type == "xgboost" and not _HAS_XGBOOST:
            best_type = "logistic"
            logger.warning("XGBoost requested but not available, using logistic")
        elif len(results) > 1:
            # Compare Brier scores — lower is better
            lr_brier = results["logistic"]["holdout_metrics"]["brier_score"]
            xgb_brier = results["xgboost"]["holdout_metrics"]["brier_score"]
            if xgb_brier < lr_brier:
                best_type = "xgboost"
            else:
                best_type = "logistic"
            logger.info(
                f"Model comparison — Logistic Brier: {lr_brier:.4f}, "
                f"XGBoost Brier: {xgb_brier:.4f} → using {best_type}"
            )
    else:
        best_type = "logistic" if not _HAS_XGBOOST else model_type

    best = results[best_type]

    return {
        "model": best["model"],
        "encoder": encoder,
        "cv_metrics": best.get("cv_metrics", {}),
        "holdout_metrics": best.get("holdout_metrics", {}),
        "model_type": best_type,
        "config": config,
        "holdout_season": holdout_season,
        "all_results": results,
    }


def _train_and_evaluate_logistic(
    X_train: np.ndarray,
    y_train: pd.Series,
    X_holdout: np.ndarray,
    y_holdout: pd.Series,
    config: ModelConfig,
    seed: int,
) -> dict[str, Any]:
    """Train logistic regression with CV and evaluate on holdout.

    Args:
        X_train: Encoded training features.
        y_train: Training labels.
        X_holdout: Encoded holdout features.
        y_holdout: Holdout labels.
        config: Model config.
        seed: Random seed.

    Returns:
        Dict with 'model', 'cv_metrics', 'holdout_metrics'.
    """
    # Cross-validation
    cv_scores = {"brier_score": [], "log_loss": [], "auc": []}
    skf = StratifiedKFold(
        n_splits=config.cv_folds, shuffle=True, random_state=seed
    )

    for train_idx, val_idx in skf.split(X_train, y_train):
        X_tr, X_val = X_train[train_idx], X_train[val_idx]
        y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]

        lr = LogisticRegression(
            C=config.regularization_C,
            max_iter=1000,
            random_state=seed,
            solver="lbfgs",
        )
        lr.fit(X_tr, y_tr)
        probs = lr.predict_proba(X_val)[:, 1]

        cv_scores["brier_score"].append(brier_score_loss(y_val, probs))
        cv_scores["log_loss"].append(log_loss(y_val, probs))
        cv_scores["auc"].append(roc_auc_score(y_val, probs))

    cv_metrics = {k: float(np.mean(v)) for k, v in cv_scores.items()}
    logger.info(f"Logistic CV — Brier: {cv_metrics['brier_score']:.4f}, "
                f"AUC: {cv_metrics['auc']:.4f}")

    # Final model on full training set
    model = LogisticRegression(
        C=config.regularization_C,
        max_iter=1000,
        random_state=seed,
        solver="lbfgs",
    )
    model.fit(X_train, y_train)

    # Holdout evaluation
    holdout_metrics = {}
    if len(X_holdout) > 0:
        probs = model.predict_proba(X_holdout)[:, 1]
        holdout_metrics = _compute_eval_metrics(y_holdout, probs)
        logger.info(f"Logistic holdout — Brier: {holdout_metrics['brier_score']:.4f}, "
                    f"AUC: {holdout_metrics['auc']:.4f}")

    return {"model": model, "cv_metrics": cv_metrics, "holdout_metrics": holdout_metrics}


def _train_and_evaluate_xgboost(
    X_train: np.ndarray,
    y_train: pd.Series,
    X_holdout: np.ndarray,
    y_holdout: pd.Series,
    config: ModelConfig,
    seed: int,
) -> dict[str, Any]:
    """Train XGBoost classifier with CV and evaluate on holdout.

    Args:
        X_train: Encoded training features.
        y_train: Training labels.
        X_holdout: Encoded holdout features.
        y_holdout: Holdout labels.
        config: Model config.
        seed: Random seed.

    Returns:
        Dict with 'model', 'cv_metrics', 'holdout_metrics'.
    """
    cv_scores = {"brier_score": [], "log_loss": [], "auc": []}
    skf = StratifiedKFold(
        n_splits=config.cv_folds, shuffle=True, random_state=seed
    )

    for train_idx, val_idx in skf.split(X_train, y_train):
        X_tr, X_val = X_train[train_idx], X_train[val_idx]
        y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]

        clf = xgb.XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.1,
            random_state=seed,
            eval_metric="logloss",
            verbosity=0,
        )
        clf.fit(X_tr, y_tr)
        probs = clf.predict_proba(X_val)[:, 1]

        cv_scores["brier_score"].append(brier_score_loss(y_val, probs))
        cv_scores["log_loss"].append(log_loss(y_val, probs))
        cv_scores["auc"].append(roc_auc_score(y_val, probs))

    cv_metrics = {k: float(np.mean(v)) for k, v in cv_scores.items()}
    logger.info(f"XGBoost CV — Brier: {cv_metrics['brier_score']:.4f}, "
                f"AUC: {cv_metrics['auc']:.4f}")

    # Final model on full training set
    model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.1,
        random_state=seed,
        eval_metric="logloss",
        verbosity=0,
    )
    model.fit(X_train, y_train)

    # Holdout evaluation
    holdout_metrics = {}
    if len(X_holdout) > 0:
        probs = model.predict_proba(X_holdout)[:, 1]
        holdout_metrics = _compute_eval_metrics(y_holdout, probs)
        logger.info(f"XGBoost holdout — Brier: {holdout_metrics['brier_score']:.4f}, "
                    f"AUC: {holdout_metrics['auc']:.4f}")

    return {"model": model, "cv_metrics": cv_metrics, "holdout_metrics": holdout_metrics}


def _compute_eval_metrics(
    y_true: pd.Series, y_pred: np.ndarray
) -> dict[str, float]:
    """Compute standard evaluation metrics for probability predictions.

    Args:
        y_true: Binary ground truth.
        y_pred: Predicted probabilities.

    Returns:
        Dict with brier_score, log_loss, auc, and calibration buckets.
    """
    metrics: dict[str, Any] = {
        "brier_score": float(brier_score_loss(y_true, y_pred)),
        "log_loss": float(log_loss(y_true, y_pred)),
        "auc": float(roc_auc_score(y_true, y_pred)),
    }

    # Calibration: predicted probability buckets vs actual completion rate
    cal_buckets = []
    edges = np.arange(0, 1.1, 0.1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (y_pred >= lo) & (y_pred < hi)
        n = int(mask.sum())
        if n > 0:
            actual_rate = float(y_true[mask].mean())
            pred_mean = float(y_pred[mask].mean())
            cal_buckets.append({
                "bin": f"{lo:.1f}-{hi:.1f}",
                "n": n,
                "predicted_mean": round(pred_mean, 4),
                "actual_rate": round(actual_rate, 4),
            })
    metrics["calibration"] = cal_buckets

    return metrics


# ---------------------------------------------------------------------------
# Model persistence
# ---------------------------------------------------------------------------

def save_cpoe_model(
    result: dict[str, Any],
    config: ModelConfig,
) -> tuple[Path, Path]:
    """Save trained CPOE model and evaluation metrics.

    Args:
        result: Output from train_cpoe_model().
        config: Model config with output paths.

    Returns:
        Tuple of (model_path, eval_path).
    """
    root = project_root()
    model_path = root / config.model_path
    eval_path = root / config.eval_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    eval_path.parent.mkdir(parents=True, exist_ok=True)

    # Save model + encoder together
    artifact = {
        "model": result["model"],
        "encoder": result["encoder"],
        "model_type": result["model_type"],
    }
    joblib.dump(artifact, model_path)
    logger.info(f"CPOE model saved → {model_path}")

    # Save evaluation metrics
    eval_data = {
        "model_type": result["model_type"],
        "holdout_season": result.get("holdout_season"),
        "cv_metrics": result.get("cv_metrics", {}),
        "holdout_metrics": result.get("holdout_metrics", {}),
    }
    # Include comparison if both models were trained
    all_results = result.get("all_results", {})
    if len(all_results) > 1:
        eval_data["model_comparison"] = {
            k: v.get("holdout_metrics", {})
            for k, v in all_results.items()
        }

    with open(eval_path, "w") as f:
        json.dump(eval_data, f, indent=2, default=str)
    logger.info(f"CPOE eval metrics saved → {eval_path}")

    return model_path, eval_path


def load_cpoe_model(config: ModelConfig) -> dict[str, Any]:
    """Load a previously saved CPOE model.

    Args:
        config: Model config with model_path.

    Returns:
        Dict with 'model', 'encoder', 'model_type'.
    """
    root = project_root()
    model_path = root / config.model_path
    artifact = joblib.load(model_path)
    logger.info(f"CPOE model loaded ← {model_path}")
    return artifact


# ---------------------------------------------------------------------------
# CPOE computation
# ---------------------------------------------------------------------------

def compute_play_cpoe(
    plays: pd.DataFrame,
    model_artifact: dict[str, Any],
    features: list[str],
) -> pd.DataFrame:
    """Compute per-play CPOE values using the trained model.

    Args:
        plays: Play-level DataFrame (pass attempts).
        model_artifact: Dict with 'model' and 'encoder'.
        features: Feature names from config.

    Returns:
        DataFrame with cpoe_pred and cpoe_value columns added (only for
        eligible pass attempts; others are NaN).
    """
    df = plays.copy()
    model = model_artifact["model"]
    encoder = model_artifact["encoder"]

    # Identify eligible plays: pass attempts, not sacks, air_yards present
    eligible = (
        (df[COL.PLAY_TYPE] == PlayType.PASS)
        & (df[COL.SACK] != 1)
        & (df[COL.QB_SPIKE] != 1)
        & (df[COL.QB_KNEEL] != 1)
        & (df[COL.AIR_YARDS].notna())
    )

    # Initialize columns
    df[DCOL.CPOE_PRED] = np.nan
    df[DCOL.CPOE_VALUE] = np.nan

    if eligible.sum() == 0:
        return df

    elig_df = df.loc[eligible].copy()

    # Prepare features
    elig_df[DCOL.AIR_YARDS_SQUARED] = elig_df[COL.AIR_YARDS] ** 2
    if COL.IS_PLAY_ACTION not in elig_df.columns:
        elig_df[COL.IS_PLAY_ACTION] = 0
    elig_df[COL.IS_PLAY_ACTION] = elig_df[COL.IS_PLAY_ACTION].fillna(0).astype(int)
    elig_df[COL.PASS_LOCATION] = elig_df[COL.PASS_LOCATION].fillna("middle")
    elig_df[COL.DOWN] = elig_df[COL.DOWN].fillna(0).astype(int)
    for col in [COL.QB_HIT, DCOL.UNDER_PRESSURE]:
        elig_df[col] = elig_df[col].fillna(0).astype(int)

    feature_cols = _resolve_feature_columns(features)
    X_raw = elig_df[feature_cols]
    X_encoded, _ = _encode_features(X_raw, encoder=encoder, fit=False)

    # Predict
    probs = model.predict_proba(X_encoded)[:, 1]

    df.loc[eligible, DCOL.CPOE_PRED] = probs
    df.loc[eligible, DCOL.CPOE_VALUE] = (
        df.loc[eligible, COL.COMPLETE_PASS].astype(float) - probs
    )

    logger.info(
        f"CPOE computed for {eligible.sum():,} plays. "
        f"Mean CPOE: {df[DCOL.CPOE_VALUE].mean():.4f}"
    )

    return df


def compute_player_cpoe(
    plays: pd.DataFrame,
    min_dropbacks: int = 100,
) -> pd.DataFrame:
    """Aggregate per-play CPOE to player-season level.

    Args:
        plays: DataFrame with cpoe_value column.
        min_dropbacks: Minimum dropbacks for inclusion.

    Returns:
        Player-level DataFrame with mean_cpoe, cpoe plays count.
    """
    df = plays[plays[DCOL.CPOE_VALUE].notna()].copy()

    agg = df.groupby([COL.PASSER_PLAYER_ID, COL.SEASON]).agg(
        player_name=(COL.PASSER_PLAYER_NAME, "first"),
        mean_cpoe=(DCOL.CPOE_VALUE, "mean"),
        cpoe_plays=(DCOL.CPOE_VALUE, "count"),
    ).reset_index()

    agg = agg.rename(columns={COL.PASSER_PLAYER_ID: "player_id", COL.SEASON: "season"})
    agg = agg[agg["cpoe_plays"] >= min_dropbacks].copy()

    return agg.sort_values("mean_cpoe", ascending=False).reset_index(drop=True)


def compare_cpoe_to_nflverse(
    plays: pd.DataFrame,
    min_dropbacks: int = 100,
) -> float:
    """Compare our CPOE to nflverse's built-in cpoe column.

    Computes Pearson correlation at the player-season level.

    Args:
        plays: DataFrame with both cpoe_value and cpoe (nflverse) columns.
        min_dropbacks: Minimum dropbacks for inclusion.

    Returns:
        Pearson correlation coefficient.
    """
    df = plays[
        plays[DCOL.CPOE_VALUE].notna() & plays[COL.CPOE].notna()
    ].copy()

    if len(df) == 0:
        logger.warning("No plays with both CPOE values for comparison")
        return 0.0

    # Aggregate to player-season
    agg = df.groupby([COL.PASSER_PLAYER_ID, COL.SEASON]).agg(
        our_cpoe=(DCOL.CPOE_VALUE, "mean"),
        nfl_cpoe=(COL.CPOE, "mean"),
        n_plays=(DCOL.CPOE_VALUE, "count"),
    ).reset_index()

    agg = agg[agg["n_plays"] >= min_dropbacks]

    if len(agg) < 3:
        logger.warning(f"Only {len(agg)} player-seasons for CPOE comparison")
        return 0.0

    corr = float(agg["our_cpoe"].corr(agg["nfl_cpoe"]))
    logger.info(
        f"CPOE correlation with nflverse: r={corr:.4f} "
        f"({len(agg)} player-seasons)"
    )

    if corr < 0.85:
        logger.warning(
            f"CPOE correlation {corr:.4f} is below 0.85 threshold — "
            "check feature engineering"
        )

    return corr
