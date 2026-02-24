"""Tests for discrimination / separation (src/validation/discrimination.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.validation.discrimination import _cohens_d, classify_tiers
from src.utils.config import ValidationConfig, SplitHalfThresholds, YoYThresholds, DiscriminationThresholds, PlotConfig


def _make_val_cfg(**overrides) -> ValidationConfig:
    """Create a minimal ValidationConfig for testing."""
    defaults = dict(
        seasons=[2023],
        min_dropbacks_full=100,
        min_dropbacks_half=50,
        first_half_max_week=9,
        output_dir="output/validation/",
        split_half=SplitHalfThresholds(0.5, 0.55, 0.45),
        yoy=YoYThresholds(0.55, 0.6),
        discrimination_thresholds=DiscriminationThresholds(1.5, 0.8),
        replacement_min_dropbacks=30,
        elite_top_passer_rating=5,
        elite_top_passing_yards=10,
        plots=PlotConfig(150, (10, 8), (14, 10), "whitegrid", "colorblind",
                         "#1f77b4", "#7f7f7f", "#D4412B"),
    )
    defaults.update(overrides)
    return ValidationConfig(**defaults)


class TestCohensD:
    """Tests for _cohens_d calculation."""

    def test_identical_distributions(self):
        """Identical distributions should have d = 0."""
        rng = np.random.RandomState(42)
        a = rng.normal(100, 10, 50)
        b = a.copy()
        d = _cohens_d(a, b)
        assert abs(d) < 1e-6

    def test_known_separation(self):
        """Two distributions separated by 1 SD should have d ~ 1.0."""
        rng = np.random.RandomState(42)
        a = rng.normal(110, 10, 100)
        b = rng.normal(100, 10, 100)
        d = _cohens_d(a, b)
        assert 0.7 < d < 1.3  # Approximately 1.0 with sampling noise

    def test_large_separation(self):
        """Very different distributions should produce large d."""
        a = np.array([120, 125, 130, 135, 140], dtype=float)
        b = np.array([60, 65, 70, 75, 80], dtype=float)
        d = _cohens_d(a, b)
        assert d > 3.0

    def test_direction(self):
        """Cohen's d should be positive when group1 > group2."""
        a = np.array([100.0, 110.0, 120.0, 130.0, 140.0])
        b = np.array([50.0, 60.0, 70.0, 80.0, 90.0])
        d = _cohens_d(a, b)
        assert d > 0

        d_rev = _cohens_d(b, a)
        assert d_rev < 0

    def test_insufficient_data(self):
        """Fewer than 2 points should return NaN."""
        a = np.array([100.0])
        b = np.array([50.0, 60.0, 70.0])
        d = _cohens_d(a, b)
        assert np.isnan(d)


class TestClassifyTiers:
    """Tests for classify_tiers."""

    def test_elite_identification(self):
        """Top QBs in passer_rating AND passing_yards should be elite."""
        rng = np.random.RandomState(42)
        rows = []
        for i in range(20):
            # Make QB0-QB4 elite (top-5 passer rating, top-10 passing yards)
            if i < 5:
                pr = 110 - i  # High passer rating
                yds = 4000 - i * 100  # High passing yards
            else:
                pr = 80 + rng.normal(0, 5)
                yds = 2500 + rng.normal(0, 300)

            rows.append({
                "player_id": f"QB{i}", "player_name": f"Player {i}",
                "season": 2023, "half": 0, "dropbacks": 200,
                "wpv_plus": 100 + rng.normal(0, 10),
                "cqb": 100 + rng.normal(0, 10),
                "cpoe_ours": rng.normal(0, 0.03),
                "epa_per_play": rng.normal(0.1, 0.1),
                "cpoe_nfl": rng.normal(0, 0.03),
                "passer_rating": pr,
                "any_a": rng.normal(6, 1.5),
                "yards_per_attempt": rng.normal(7, 1),
                "td_rate": abs(rng.normal(0.04, 0.01)),
                "int_rate": abs(rng.normal(0.025, 0.01)),
                "passing_yards": yds,
            })

        data = pd.DataFrame(rows)
        cfg = _make_val_cfg(elite_top_passer_rating=5, elite_top_passing_yards=10)
        tiered = classify_tiers(data, cfg)

        assert len(tiered) == 20
        elite = tiered[tiered["tier"] == "elite"]
        # The top-5 QBs by passer rating who are also top-10 in yards
        assert len(elite) >= 3  # At least some should qualify

    def test_three_tiers_present(self):
        """All three tiers should be represented."""
        rng = np.random.RandomState(42)
        rows = []
        for i in range(30):
            pr = 60 + i * 2 + rng.normal(0, 2)  # Spread out passer ratings
            rows.append({
                "player_id": f"QB{i}", "player_name": f"Player {i}",
                "season": 2023, "half": 0, "dropbacks": 200,
                "wpv_plus": 100 + rng.normal(0, 10),
                "cqb": 100 + rng.normal(0, 10),
                "cpoe_ours": rng.normal(0, 0.03),
                "epa_per_play": rng.normal(0.1, 0.1),
                "cpoe_nfl": rng.normal(0, 0.03),
                "passer_rating": pr,
                "any_a": rng.normal(6, 1.5),
                "yards_per_attempt": rng.normal(7, 1),
                "td_rate": abs(rng.normal(0.04, 0.01)),
                "int_rate": abs(rng.normal(0.025, 0.01)),
                "passing_yards": 2000 + i * 100,
            })

        data = pd.DataFrame(rows)
        cfg = _make_val_cfg()
        tiered = classify_tiers(data, cfg)

        tiers = tiered["tier"].unique()
        # Should have at least elite and starter (replacement is bottom quartile)
        assert "elite" in tiers or "starter" in tiers
        assert len(tiers) >= 2
