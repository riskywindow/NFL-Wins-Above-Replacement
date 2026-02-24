"""Tests for the CPOE model (src/tier2/cpoe_model.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.schema import COL, DCOL
from src.utils.config import ModelConfig
from src.tier2.cpoe_model import (
    prepare_training_data,
    _resolve_feature_columns,
    _encode_features,
    train_cpoe_model,
    compute_play_cpoe,
)


def _make_synthetic_passes(n: int = 500, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic pass play data for testing.

    Args:
        n: Number of plays.
        seed: Random seed.

    Returns:
        Synthetic play DataFrame mimicking processed PBP data.
    """
    rng = np.random.RandomState(seed)
    air_yards = rng.uniform(-5, 50, n)
    complete = (rng.random(n) > 0.4).astype(float)

    df = pd.DataFrame({
        COL.PLAY_TYPE: "pass",
        COL.AIR_YARDS: air_yards,
        COL.COMPLETE_PASS: complete,
        COL.SACK: 0.0,
        COL.QB_SPIKE: 0.0,
        COL.QB_KNEEL: 0.0,
        COL.QB_HIT: rng.choice([0.0, 1.0], n, p=[0.8, 0.2]),
        COL.PASS_LOCATION: rng.choice(["left", "middle", "right"], n),
        COL.DOWN: rng.choice([1.0, 2.0, 3.0, 4.0], n),
        COL.IS_PLAY_ACTION: rng.choice([0.0, 1.0], n, p=[0.7, 0.3]),
        DCOL.UNDER_PRESSURE: 0.0,
        COL.SEASON: rng.choice([2022, 2023, 2024], n),
        COL.PASSER_PLAYER_ID: rng.choice(["QB1", "QB2", "QB3"], n),
        COL.PASSER_PLAYER_NAME: "Test QB",
        DCOL.OUTCOME_BUCKET: "SHORT_COMP",
        COL.YARDS_GAINED: rng.uniform(0, 30, n),
        COL.YARDS_AFTER_CATCH: rng.uniform(0, 15, n),
        COL.CPOE: rng.normal(0, 5, n),
    })
    df.loc[df[COL.QB_HIT] == 1, DCOL.UNDER_PRESSURE] = 1.0
    return df


def _make_model_config(**overrides) -> ModelConfig:
    """Build a ModelConfig for testing."""
    defaults = dict(
        model_type="logistic",
        features=["air_yards", "air_yards_squared", "pass_location",
                   "under_pressure", "qb_hit", "is_play_action", "down"],
        cv_folds=2,
        holdout_latest_season=True,
        regularization_C=1.0,
        random_seed=42,
        model_path="output/models/cpoe_model_test.pkl",
        eval_path="output/models/cpoe_eval_test.json",
    )
    defaults.update(overrides)
    return ModelConfig(**defaults)


class TestPrepareTrainingData:
    """Tests for prepare_training_data()."""

    def test_excludes_sacks(self):
        df = _make_synthetic_passes(100)
        df.loc[0:9, COL.SACK] = 1.0
        features = ["air_yards", "air_yards_squared", "pass_location",
                     "under_pressure", "qb_hit", "is_play_action", "down"]
        filtered, target, X = prepare_training_data(df, features)
        assert len(filtered) == 90

    def test_excludes_spikes(self):
        df = _make_synthetic_passes(100)
        df.loc[0:4, COL.QB_SPIKE] = 1.0
        features = ["air_yards", "air_yards_squared", "pass_location",
                     "under_pressure", "qb_hit", "is_play_action", "down"]
        filtered, target, X = prepare_training_data(df, features)
        assert len(filtered) == 95

    def test_excludes_null_air_yards(self):
        df = _make_synthetic_passes(100)
        df.loc[0:4, COL.AIR_YARDS] = np.nan
        features = ["air_yards", "air_yards_squared", "pass_location",
                     "under_pressure", "qb_hit", "is_play_action", "down"]
        filtered, target, X = prepare_training_data(df, features)
        assert len(filtered) == 95

    def test_target_is_binary(self):
        df = _make_synthetic_passes(100)
        features = ["air_yards", "air_yards_squared"]
        _, target, _ = prepare_training_data(df, features)
        assert set(target.unique()).issubset({0, 1})


class TestCPOEModelTraining:
    """Tests for train_cpoe_model()."""

    def test_trains_without_error(self):
        df = _make_synthetic_passes(300)
        cfg = _make_model_config(cv_folds=2)
        result = train_cpoe_model(df, cfg)
        assert "model" in result
        assert "encoder" in result
        assert result["model_type"] == "logistic"

    def test_predicted_probabilities_between_0_and_1(self):
        df = _make_synthetic_passes(300)
        cfg = _make_model_config(cv_folds=2)
        result = train_cpoe_model(df, cfg)
        artifact = {
            "model": result["model"],
            "encoder": result["encoder"],
            "model_type": result["model_type"],
        }
        out = compute_play_cpoe(df, artifact, cfg.features)
        preds = out[DCOL.CPOE_PRED].dropna()
        assert (preds >= 0).all(), f"Min pred: {preds.min()}"
        assert (preds <= 1).all(), f"Max pred: {preds.max()}"

    def test_cpoe_residuals_approximately_sum_to_zero(self):
        df = _make_synthetic_passes(500)
        cfg = _make_model_config(cv_folds=2, holdout_latest_season=False)
        result = train_cpoe_model(df, cfg)
        artifact = {
            "model": result["model"],
            "encoder": result["encoder"],
            "model_type": result["model_type"],
        }
        out = compute_play_cpoe(df, artifact, cfg.features)
        cpoe_vals = out[DCOL.CPOE_VALUE].dropna()
        # Mean CPOE should be close to 0 (within reason for small samples)
        assert abs(cpoe_vals.mean()) < 0.15, (
            f"Mean CPOE is {cpoe_vals.mean():.4f}, expected close to 0"
        )

    def test_handles_missing_pass_location(self):
        """Model should handle plays where pass_location was filtered upstream."""
        df = _make_synthetic_passes(200)
        # Set some pass_location to NaN — prepare_training_data should fill with "middle"
        df.loc[0:9, COL.PASS_LOCATION] = np.nan
        cfg = _make_model_config(cv_folds=2)
        result = train_cpoe_model(df, cfg)
        assert result["model"] is not None

    def test_holdout_metrics_populated(self):
        df = _make_synthetic_passes(300)
        cfg = _make_model_config(cv_folds=2)
        result = train_cpoe_model(df, cfg)
        metrics = result.get("holdout_metrics", {})
        assert "brier_score" in metrics
        assert "auc" in metrics
        assert 0 <= metrics["brier_score"] <= 1
        assert 0 <= metrics["auc"] <= 1
