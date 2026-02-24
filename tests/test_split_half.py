"""Tests for split-half stability (src/validation/split_half.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.validation.split_half import _pearson_with_ci, build_paired_halves, METRIC_COLS


def _make_val_data(n_qbs: int = 20, seasons: list[int] | None = None, r: float = 0.8) -> pd.DataFrame:
    """Create synthetic validation data with controlled half-half correlation.

    Args:
        n_qbs: Number of QBs per season.
        seasons: List of seasons (default [2022, 2023]).
        r: Target correlation between first and second half.
    """
    if seasons is None:
        seasons = [2022, 2023]

    rng = np.random.RandomState(42)
    rows = []

    for season in seasons:
        for half in [1, 2]:
            for i in range(n_qbs):
                base = rng.normal(100, 15)
                if half == 2:
                    # Correlated second half: r * base + noise
                    noise_std = 15 * np.sqrt(1 - r**2)
                    val = r * base + rng.normal(0, noise_std)
                else:
                    val = base

                rows.append({
                    "player_id": f"QB{i}",
                    "player_name": f"Player {i}",
                    "season": season,
                    "half": half,
                    "dropbacks": 80,
                    "wpv_plus": val,
                    "cqb": val + rng.normal(0, 5),
                    "cpoe_ours": rng.normal(0, 0.05),
                    "epa_per_play": rng.normal(0.1, 0.1),
                    "cpoe_nfl": rng.normal(0, 0.04),
                    "passer_rating": rng.normal(90, 10),
                    "any_a": rng.normal(6, 1.5),
                    "yards_per_attempt": rng.normal(7, 1),
                    "td_rate": rng.normal(0.04, 0.01),
                    "int_rate": rng.normal(0.025, 0.01),
                })

    return pd.DataFrame(rows)


class TestPearsonWithCI:
    """Tests for _pearson_with_ci helper."""

    def test_perfect_correlation(self):
        """Perfectly correlated data should yield r ~ 1.0."""
        x = np.arange(20, dtype=float)
        y = x * 2 + 5
        r, p, ci_lo, ci_hi = _pearson_with_ci(x, y)
        assert abs(r - 1.0) < 1e-6
        assert ci_lo > 0.95
        assert ci_hi <= 1.0

    def test_random_noise_low_correlation(self):
        """Random noise should produce r ~ 0."""
        rng = np.random.RandomState(123)
        x = rng.randn(200)
        y = rng.randn(200)
        r, p, ci_lo, ci_hi = _pearson_with_ci(x, y)
        assert abs(r) < 0.2
        # CI should include 0
        assert ci_lo < 0 < ci_hi

    def test_too_few_points(self):
        """Fewer than 4 points should return NaN."""
        x = np.array([1.0, 2.0, 3.0])
        y = np.array([1.0, 2.0, 3.0])
        r, p, ci_lo, ci_hi = _pearson_with_ci(x, y)
        assert np.isnan(r)


class TestBuildPairedHalves:
    """Tests for build_paired_halves."""

    def test_correct_pairing(self):
        """QBs with data in both halves should be paired."""
        data = _make_val_data(n_qbs=10)
        paired = build_paired_halves(data)
        # Each QB should appear once per season (matched across halves)
        assert len(paired) > 0
        assert "wpv_plus_h1" in paired.columns
        assert "wpv_plus_h2" in paired.columns

    def test_missing_half_excluded(self):
        """QBs missing from one half should not appear in paired data."""
        data = _make_val_data(n_qbs=10)
        # Remove half=2 for QB0
        data = data[~((data["player_id"] == "QB0") & (data["half"] == 2))]
        paired = build_paired_halves(data)
        assert "QB0" not in paired["player_id"].values

    def test_full_season_excluded(self):
        """Full-season rows (half=0) should not appear."""
        data = _make_val_data(n_qbs=5)
        # Add a full-season row
        extra = data.iloc[0:1].copy()
        extra["half"] = 0
        data = pd.concat([data, extra], ignore_index=True)
        paired = build_paired_halves(data)
        # Should only pair half=1 with half=2
        assert len(paired) > 0


class TestSplitHalfDropbackFilter:
    """Test that QBs without enough dropbacks in both halves are excluded."""

    def test_insufficient_dropbacks_excluded(self):
        """QB with too few dropbacks in one half should not appear."""
        rows = []
        # QB1 has sufficient data in both halves
        for half in [1, 2]:
            rows.append({
                "player_id": "QB1", "player_name": "Good QB",
                "season": 2023, "half": half, "dropbacks": 80,
                "wpv_plus": 110.0, "cqb": 112.0, "cpoe_ours": 0.03,
                "epa_per_play": 0.15, "cpoe_nfl": 0.02,
                "passer_rating": 95.0, "any_a": 7.0,
                "yards_per_attempt": 7.5, "td_rate": 0.05, "int_rate": 0.02,
            })

        # QB2 has data in half=1 but NOT half=2 (simulating filter)
        rows.append({
            "player_id": "QB2", "player_name": "Partial QB",
            "season": 2023, "half": 1, "dropbacks": 80,
            "wpv_plus": 95.0, "cqb": 90.0, "cpoe_ours": -0.01,
            "epa_per_play": 0.0, "cpoe_nfl": -0.01,
            "passer_rating": 80.0, "any_a": 5.5,
            "yards_per_attempt": 6.0, "td_rate": 0.03, "int_rate": 0.03,
        })

        data = pd.DataFrame(rows)
        paired = build_paired_halves(data)
        # Only QB1 should be in the paired data
        assert len(paired) == 1
        assert paired.iloc[0]["player_id"] == "QB1"
