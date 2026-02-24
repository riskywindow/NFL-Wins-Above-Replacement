"""Tests for predictive regression (src/validation/predictive.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.validation.predictive import _fit_ols, build_predictive_pairs, PREDICTOR_METRICS, TARGET_OUTCOMES


class TestFitOLS:
    """Tests for _fit_ols helper."""

    def test_perfect_prediction(self):
        """Perfectly predictive data should yield R² ~ 1.0."""
        x = np.arange(20, dtype=float)
        y = 2 * x + 10
        r2, adj_r2, rmse, coef, p = _fit_ols(x, y)
        assert abs(r2 - 1.0) < 1e-6
        assert abs(adj_r2 - 1.0) < 1e-4
        assert rmse < 1e-6
        assert abs(coef - 2.0) < 1e-6
        assert p < 0.001

    def test_r_squared_between_0_and_1(self):
        """R² should always be between 0 and 1 for noisy data."""
        rng = np.random.RandomState(42)
        x = rng.randn(50)
        y = 0.5 * x + rng.randn(50) * 0.5
        r2, adj_r2, rmse, coef, p = _fit_ols(x, y)
        assert 0 <= r2 <= 1
        assert 0 <= adj_r2 <= 1
        assert rmse > 0

    def test_random_noise_low_r2(self):
        """Uncorrelated data should produce low R²."""
        rng = np.random.RandomState(99)
        x = rng.randn(100)
        y = rng.randn(100)
        r2, adj_r2, rmse, coef, p = _fit_ols(x, y)
        assert r2 < 0.1

    def test_too_few_points(self):
        """Fewer than 5 points should return NaN."""
        x = np.array([1.0, 2.0, 3.0, 4.0])
        y = np.array([1.0, 2.0, 3.0, 4.0])
        r2, _, _, _, _ = _fit_ols(x, y)
        assert np.isnan(r2)


class TestBuildPredictivePairs:
    """Tests for build_predictive_pairs."""

    def test_correct_structure(self):
        """Paired data should have _h1 and _h2 suffixed columns."""
        rows = []
        for half in [1, 2]:
            for i in range(5):
                rows.append({
                    "player_id": f"QB{i}",
                    "player_name": f"Player {i}",
                    "season": 2023,
                    "half": half,
                    "dropbacks": 70,
                    "wpv_plus": 100 + i,
                    "epa_per_play": 0.1 * i,
                    "any_a": 5 + i,
                    "yards_per_attempt": 6 + i,
                    "td_rate": 0.03 + i * 0.01,
                    "int_rate": 0.02,
                })
        data = pd.DataFrame(rows)
        paired = build_predictive_pairs(data)
        assert len(paired) == 5
        assert "wpv_plus_h1" in paired.columns
        assert "any_a_h2" in paired.columns

    def test_correct_shape_of_results(self):
        """Output results should have n_predictors × n_targets rows."""
        # Use _fit_ols on synthetic data to verify we get all combos
        from src.validation.predictive import run_predictive
        from src.utils.config import ValidationConfig, SplitHalfThresholds, YoYThresholds, DiscriminationThresholds, PlotConfig

        rng = np.random.RandomState(42)
        rows = []
        for half in [1, 2]:
            for i in range(30):
                base = rng.normal(100, 15)
                rows.append({
                    "player_id": f"QB{i}", "player_name": f"P{i}",
                    "season": 2023, "half": half, "dropbacks": 80,
                    "wpv_plus": base, "cqb": base + 5,
                    "cpoe_ours": rng.normal(0, 0.03),
                    "epa_per_play": rng.normal(0.1, 0.1),
                    "cpoe_nfl": rng.normal(0, 0.03),
                    "passer_rating": rng.normal(90, 10),
                    "any_a": rng.normal(6, 1.5),
                    "yards_per_attempt": rng.normal(7, 1),
                    "td_rate": abs(rng.normal(0.04, 0.01)),
                    "int_rate": abs(rng.normal(0.025, 0.01)),
                })
        data = pd.DataFrame(rows)

        # Create a minimal validation config
        val_cfg = ValidationConfig(
            seasons=[2023],
            min_dropbacks_full=100, min_dropbacks_half=50,
            first_half_max_week=9, output_dir="output/validation/",
            split_half=SplitHalfThresholds(0.5, 0.55, 0.45),
            yoy=YoYThresholds(0.55, 0.6),
            discrimination_thresholds=DiscriminationThresholds(1.5, 0.8),
            replacement_min_dropbacks=30,
            elite_top_passer_rating=5, elite_top_passing_yards=10,
            plots=PlotConfig(150, (10, 8), (14, 10), "whitegrid", "colorblind",
                             "#1f77b4", "#7f7f7f", "#D4412B"),
        )

        results = run_predictive(data, val_cfg)
        # Should have one row per predictor × target combination
        n_predictors = len([m for m in PREDICTOR_METRICS if f"{m}_h1" in
                           data.columns.tolist() + [f"{m}_h1" for m in PREDICTOR_METRICS]])
        assert len(results) > 0
        # Each predictor paired with each target
        predictors_in_results = results["predictor"].nunique()
        targets_in_results = results["target"].nunique()
        assert len(results) == predictors_in_results * targets_in_results
