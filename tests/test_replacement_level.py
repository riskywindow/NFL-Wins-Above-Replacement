"""Tests for src/tier3/replacement_level.py — Replacement level calibration."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# ---------------------------------------------------------------------------
# Synthetic data helpers
# ---------------------------------------------------------------------------

def _make_synthetic_cqb_data(
    n_starters: int = 30,
    n_replacement: int = 15,
    starter_cqb_mean: float = 100.0,
    replacement_cqb_mean: float = 84.0,
    seasons: list[int] | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Create synthetic cQB data with known starter and replacement populations.

    Starters: 300+ dropbacks, cQB ~ 100
    Replacement: 30-200 dropbacks, cQB ~ 84

    Returns:
        DataFrame with player_id, season, total_plays, cqb, wpv_plus.
    """
    rng = np.random.RandomState(seed)
    if seasons is None:
        seasons = [2022, 2023, 2024]

    rows = []
    for season in seasons:
        # Starters
        for i in range(n_starters):
            rows.append({
                "player_id": f"STARTER_{i}",
                "player_name": f"Starter {i}",
                "season": season,
                "total_plays": rng.randint(300, 650),
                "cqb": rng.normal(starter_cqb_mean, 12),
                "wpv_plus": rng.normal(100, 10),
            })

        # Replacement
        for i in range(n_replacement):
            rows.append({
                "player_id": f"REPL_{i}_{season}",
                "player_name": f"Replacement {i}",
                "season": season,
                "total_plays": rng.randint(30, 200),
                "cqb": rng.normal(replacement_cqb_mean, 8),
                "wpv_plus": rng.normal(92, 7),
            })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestIdentification:
    """Test replacement population identification."""

    def test_dropback_threshold_filters_correctly(self):
        """QBs with 30-200 dropbacks are identified as replacement."""
        from src.tier3.replacement_level import identify_replacement_qbs_by_dropbacks

        df = _make_synthetic_cqb_data()
        repl = identify_replacement_qbs_by_dropbacks(df, max_dropbacks=200, min_dropbacks=30)

        # All replacement QBs should have 30-200 dropbacks
        assert all(repl["total_plays"] >= 30)
        assert all(repl["total_plays"] <= 200)

        # Should capture the replacement population
        assert len(repl) > 0

    def test_high_dropback_qbs_excluded(self):
        """Starters with 300+ dropbacks should not be in replacement population."""
        from src.tier3.replacement_level import identify_replacement_qbs_by_dropbacks

        df = _make_synthetic_cqb_data()
        repl = identify_replacement_qbs_by_dropbacks(df, max_dropbacks=200, min_dropbacks=30)

        starter_ids = {f"STARTER_{i}" for i in range(30)}
        repl_ids = set(repl["player_id"])

        # No starters should be in the replacement population
        assert len(starter_ids & repl_ids) == 0

    def test_too_few_dropbacks_excluded(self):
        """QBs below min_dropbacks should be excluded."""
        from src.tier3.replacement_level import identify_replacement_qbs_by_dropbacks

        df = pd.DataFrame({
            "player_id": ["A", "B", "C"],
            "season": [2024, 2024, 2024],
            "total_plays": [10, 50, 100],
            "cqb": [80, 85, 90],
        })

        repl = identify_replacement_qbs_by_dropbacks(df, max_dropbacks=200, min_dropbacks=30)
        assert "A" not in repl["player_id"].values  # 10 < 30


class TestReplacementLevel:
    """Test replacement level computation."""

    def test_matches_known_mean(self):
        """Computed replacement level should match the known population mean."""
        from src.tier3.replacement_level import compute_replacement_level

        df = _make_synthetic_cqb_data(
            replacement_cqb_mean=84.0,
            n_replacement=50,
            seed=123,
        )

        result = compute_replacement_level(
            df, method="dropback_threshold",
            max_dropbacks=200, min_dropbacks=30,
        )

        # Should be close to 84 (the true mean)
        assert abs(result["replacement_cqb"] - 84.0) < 5.0, \
            f"Expected ~84, got {result['replacement_cqb']}"

    def test_within_expected_range(self):
        """Replacement level should be in 75-92 range."""
        from src.tier3.replacement_level import compute_replacement_level

        df = _make_synthetic_cqb_data()
        result = compute_replacement_level(df)

        assert 75 <= result["replacement_cqb"] <= 92, \
            f"Replacement cQB {result['replacement_cqb']} outside 75-92 range"

    def test_stability_check_flags_volatile(self):
        """If per-season replacement levels are volatile, std should be reported."""
        from src.tier3.replacement_level import compute_replacement_level

        # Create data with very different replacement levels per season
        rows = []
        for season, cqb_mean in [(2022, 70), (2023, 95), (2024, 80)]:
            for i in range(10):
                rows.append({
                    "player_id": f"R_{i}_{season}",
                    "season": season,
                    "total_plays": 100,
                    "cqb": cqb_mean + np.random.normal(0, 2),
                })

        df = pd.DataFrame(rows)
        result = compute_replacement_level(
            df, pool_across_seasons=True,
        )

        # Std should be > 5 for this volatile data
        assert result["replacement_cqb_std"] > 5.0

    def test_per_season_breakdown(self):
        """Result includes per-season breakdown."""
        from src.tier3.replacement_level import compute_replacement_level

        df = _make_synthetic_cqb_data(seasons=[2022, 2023, 2024])
        result = compute_replacement_level(df)

        assert "per_season" in result
        assert len(result["per_season"]) >= 2  # at least 2 seasons

    def test_empty_data_returns_default(self):
        """Empty data returns default replacement level."""
        from src.tier3.replacement_level import compute_replacement_level

        df = pd.DataFrame(columns=["player_id", "season", "total_plays", "cqb"])
        result = compute_replacement_level(df)

        assert result["replacement_cqb"] == 85.0
        assert result["n_replacement_seasons"] == 0

    def test_wpv_plus_included(self):
        """If wpv_plus column exists, replacement wPV+ is computed."""
        from src.tier3.replacement_level import compute_replacement_level

        df = _make_synthetic_cqb_data()
        result = compute_replacement_level(df)

        assert result["replacement_wpv_plus"] is not None
