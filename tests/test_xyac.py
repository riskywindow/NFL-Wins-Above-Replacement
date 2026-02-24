"""Tests for the Expected YAC (xYAC) model (src/tier2/yac_strip.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.schema import COL, DCOL
from src.utils.config import BucketConfig, CQBConfig, XYACConfig
from src.utils.constants import OutcomeBucket, PlayType
from src.tier2.yac_strip import (
    train_xyac_model,
    predict_expected_yac,
    strip_yac,
    strip_yac_partial,
    strip_yac_full,
)


def _make_xyac_cfg(**overrides) -> XYACConfig:
    defaults = dict(
        model_type="ridge",
        features=["air_yards", "air_yards_squared", "pass_location", "down", "ydstogo"],
        alpha=1.0,
        cv_folds=2,  # Fewer folds for tests
        model_path="output/models/xyac_model_test.pkl",
        eval_path="output/models/xyac_eval_test.json",
    )
    defaults.update(overrides)
    return XYACConfig(**defaults)


def _make_cqb_cfg(**overrides) -> CQBConfig:
    defaults = dict(
        cpoe_weight=0.15,
        exclude_screens=True,
        exclude_garbage_time=True,
        min_dropbacks=10,
        yac_method="partial",
        pressure_adjustment=False,
        formula_version="v2",
    )
    defaults.update(overrides)
    return CQBConfig(**defaults)


def _make_bucket_cfg() -> BucketConfig:
    return BucketConfig(
        short_comp_max=5,
        med_comp_max=15,
        td_deep_min=11,
        rush_short_max=3,
        rush_med_max=8,
        scramble_pos_min=1,
    )


def _make_synthetic_completions(n: int = 500, n_seasons: int = 3) -> pd.DataFrame:
    """Create synthetic completion data for xYAC model training."""
    rng = np.random.RandomState(42)

    rows = []
    base_season = 2020
    for i in range(n):
        air_yards = rng.uniform(1, 40)
        # YAC is partially a function of air yards (short passes get more YAC)
        expected_yac = max(0, 8 - 0.15 * air_yards + rng.normal(0, 3))
        yac = max(0, expected_yac)
        yards_gained = air_yards + yac

        season = base_season + (i % n_seasons)
        rows.append({
            COL.PLAY_TYPE: "pass",
            COL.COMPLETE_PASS: 1.0,
            COL.SACK: 0.0,
            COL.TOUCHDOWN: 0.0,
            COL.AIR_YARDS: air_yards,
            COL.YARDS_GAINED: yards_gained,
            COL.YARDS_AFTER_CATCH: yac,
            COL.PASS_LOCATION: rng.choice(["left", "middle", "right"]),
            COL.DOWN: rng.choice([1, 2, 3, 4]),
            COL.YDSTOGO: rng.uniform(1, 20),
            COL.PASSER_PLAYER_ID: f"QB{i % 5}",
            COL.PASSER_PLAYER_NAME: f"QB {i % 5}",
            COL.SEASON: season,
            DCOL.OUTCOME_BUCKET: OutcomeBucket.MED_COMP,
            DCOL.IS_SCREEN: 0,
            DCOL.UNDER_PRESSURE: 0,
            DCOL.AIR_YARDS_VALUE: air_yards,
        })

    return pd.DataFrame(rows)


def _make_completions_with_screens(n: int = 100) -> pd.DataFrame:
    """Create completions including some screens (air_yards <= 0)."""
    rng = np.random.RandomState(123)
    rows = []

    for i in range(n):
        is_screen = i < 20  # First 20 are screens
        air_yards = rng.uniform(-3, 0) if is_screen else rng.uniform(1, 30)
        yac = rng.uniform(0, 15)
        season = 2020 + (i % 3)

        rows.append({
            COL.PLAY_TYPE: "pass",
            COL.COMPLETE_PASS: 1.0,
            COL.SACK: 0.0,
            COL.TOUCHDOWN: 0.0,
            COL.AIR_YARDS: air_yards,
            COL.YARDS_GAINED: air_yards + yac,
            COL.YARDS_AFTER_CATCH: yac,
            COL.PASS_LOCATION: rng.choice(["left", "middle", "right"]),
            COL.DOWN: rng.choice([1, 2, 3, 4]),
            COL.YDSTOGO: rng.uniform(1, 20),
            COL.PASSER_PLAYER_ID: f"QB{i % 3}",
            COL.PASSER_PLAYER_NAME: f"QB {i % 3}",
            COL.SEASON: season,
            DCOL.OUTCOME_BUCKET: OutcomeBucket.SHORT_COMP if is_screen else OutcomeBucket.MED_COMP,
            DCOL.IS_SCREEN: 1 if is_screen else 0,
            DCOL.UNDER_PRESSURE: 0,
            DCOL.AIR_YARDS_VALUE: air_yards,
        })

    return pd.DataFrame(rows)


class TestXYACModelTraining:
    """Tests for train_xyac_model()."""

    def test_trains_without_error(self):
        """xYAC model should train on synthetic data without error."""
        df = _make_synthetic_completions(n=300, n_seasons=3)
        cfg = _make_xyac_cfg(cv_folds=2)

        result = train_xyac_model(df, cfg)

        assert "model" in result
        assert "encoder" in result
        assert "cv_metrics" in result
        assert "holdout_metrics" in result
        assert result["holdout_metrics"]["r2"] is not None
        assert result["holdout_metrics"]["mae"] is not None

    def test_holdout_metrics_reasonable(self):
        """Holdout R2 should be positive (model captures some signal)."""
        df = _make_synthetic_completions(n=500, n_seasons=3)
        cfg = _make_xyac_cfg(cv_folds=2)

        result = train_xyac_model(df, cfg)

        # The synthetic data has a clear air_yards -> YAC relationship
        assert result["holdout_metrics"]["r2"] > 0
        assert result["holdout_metrics"]["mae"] >= 0

    def test_screens_excluded_from_training(self):
        """Screens (air_yards <= 0) should be excluded from xYAC training data."""
        df = _make_completions_with_screens(n=200)
        cfg = _make_xyac_cfg(cv_folds=2)

        # Training should succeed and not include screens
        result = train_xyac_model(df, cfg)
        n_train = result["holdout_metrics"]["n_train"]
        n_holdout = result["holdout_metrics"]["n_holdout"]

        # Total non-screen completions: 80 out of 100 base + duplicated across seasons
        # The screens (air_yards <= 0) should be excluded
        total_in_model = n_train + n_holdout
        total_non_screens = len(df[df[COL.AIR_YARDS] > 0])
        assert total_in_model == total_non_screens


class TestXYACPredictions:
    """Tests for predict_expected_yac()."""

    def test_predicted_yac_non_negative(self):
        """Expected YAC predictions should be non-negative."""
        df = _make_synthetic_completions(n=300, n_seasons=3)
        cfg = _make_xyac_cfg(cv_folds=2)
        result = train_xyac_model(df, cfg)

        artifact = {
            "model": result["model"],
            "encoder": result["encoder"],
            "features": result["features"],
        }

        predicted = predict_expected_yac(df, artifact)
        valid = predicted[predicted[DCOL.EXPECTED_YAC].notna()]

        assert (valid[DCOL.EXPECTED_YAC] >= 0).all(), \
            "Expected YAC should never be negative"

    def test_qb_credited_yards_between_air_and_total(self):
        """qb_credited_yards should fall between air_yards and yards_gained for most plays."""
        df = _make_synthetic_completions(n=500, n_seasons=3)
        cfg = _make_xyac_cfg(cv_folds=2)
        result = train_xyac_model(df, cfg)

        artifact = {
            "model": result["model"],
            "encoder": result["encoder"],
            "features": result["features"],
        }

        predicted = predict_expected_yac(df, artifact)
        valid = predicted[predicted[DCOL.QB_CREDITED_YARDS].notna()].copy()

        # qb_credited_yards = air_yards + expected_yac
        # This should be >= air_yards (since expected_yac >= 0)
        assert (valid[DCOL.QB_CREDITED_YARDS] >= valid[COL.AIR_YARDS] - 0.01).all(), \
            "qb_credited_yards should be >= air_yards"

        # For most plays, it should be <= yards_gained (partial credit, not full)
        # Allow some tolerance since xYAC model may slightly overpredict
        fraction_bounded = (
            valid[DCOL.QB_CREDITED_YARDS] <= valid[COL.YARDS_GAINED] + 5
        ).mean()
        assert fraction_bounded > 0.7, \
            f"Expected >70% of plays to have qb_credited <= yards_gained+5, got {fraction_bounded:.1%}"

    def test_screens_get_no_prediction(self):
        """Screens (air_yards <= 0) should not get xYAC predictions."""
        df = _make_completions_with_screens(n=100)
        cfg = _make_xyac_cfg(cv_folds=2)
        result = train_xyac_model(df, cfg)

        artifact = {
            "model": result["model"],
            "encoder": result["encoder"],
            "features": result["features"],
        }

        predicted = predict_expected_yac(df, artifact)
        screens = predicted[predicted[COL.AIR_YARDS] <= 0]

        assert screens[DCOL.EXPECTED_YAC].isna().all(), \
            "Screens should not have expected YAC predictions"


class TestStripYACPartial:
    """Tests for strip_yac_partial() integration."""

    def test_partial_strip_produces_outcome_bucket_air(self):
        """strip_yac_partial should add outcome_bucket_air column."""
        df = _make_synthetic_completions(n=300, n_seasons=3)
        cfg_xyac = _make_xyac_cfg(cv_folds=2)
        result = train_xyac_model(df, cfg_xyac)

        artifact = {
            "model": result["model"],
            "encoder": result["encoder"],
            "features": result["features"],
        }

        cqb_cfg = _make_cqb_cfg(yac_method="partial")
        bucket_cfg = _make_bucket_cfg()

        stripped = strip_yac_partial(df, bucket_cfg, cqb_cfg, artifact)
        assert DCOL.OUTCOME_BUCKET_AIR in stripped.columns
        # Should have some valid buckets
        assert stripped[DCOL.OUTCOME_BUCKET_AIR].notna().sum() > 0


class TestStripYACDispatch:
    """Tests for the strip_yac() dispatcher."""

    def test_full_method_works(self):
        """yac_method='full' should use strip_yac_full()."""
        df = _make_synthetic_completions(n=50, n_seasons=2)
        cqb_cfg = _make_cqb_cfg(yac_method="full")
        bucket_cfg = _make_bucket_cfg()

        result = strip_yac(df, bucket_cfg, cqb_cfg, xyac_artifact=None)
        assert DCOL.OUTCOME_BUCKET_AIR in result.columns

    def test_none_method_preserves_buckets(self):
        """yac_method='none' should keep original outcome buckets."""
        df = _make_synthetic_completions(n=50, n_seasons=2)
        cqb_cfg = _make_cqb_cfg(yac_method="none", exclude_screens=False)
        bucket_cfg = _make_bucket_cfg()

        result = strip_yac(df, bucket_cfg, cqb_cfg, xyac_artifact=None)
        assert DCOL.OUTCOME_BUCKET_AIR in result.columns
        # With no stripping and no screen exclusion, buckets should match original
        assert (result[DCOL.OUTCOME_BUCKET_AIR] == result[DCOL.OUTCOME_BUCKET]).all()

    def test_partial_without_artifact_raises(self):
        """yac_method='partial' without xyac_artifact should raise ValueError."""
        df = _make_synthetic_completions(n=50, n_seasons=2)
        cqb_cfg = _make_cqb_cfg(yac_method="partial")
        bucket_cfg = _make_bucket_cfg()

        with pytest.raises(ValueError, match="requires a trained xYAC model"):
            strip_yac(df, bucket_cfg, cqb_cfg, xyac_artifact=None)

    def test_unknown_method_raises(self):
        """Unknown yac_method should raise ValueError."""
        df = _make_synthetic_completions(n=50, n_seasons=2)
        cqb_cfg = _make_cqb_cfg(yac_method="unknown")
        bucket_cfg = _make_bucket_cfg()

        with pytest.raises(ValueError, match="Unknown yac_method"):
            strip_yac(df, bucket_cfg, cqb_cfg, xyac_artifact=None)
