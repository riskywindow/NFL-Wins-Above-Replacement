"""Tests for year-over-year persistence (src/validation/year_over_year.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.validation.year_over_year import build_consecutive_pairs


def _make_yoy_data(
    n_qbs: int = 15,
    seasons: list[int] | None = None,
    r: float = 0.7,
) -> pd.DataFrame:
    """Create synthetic full-season validation data with known YoY correlation."""
    if seasons is None:
        seasons = [2021, 2022, 2023]

    rng = np.random.RandomState(42)
    rows = []

    prev_vals = {}
    for season in seasons:
        for i in range(n_qbs):
            pid = f"QB{i}"
            if pid in prev_vals:
                base = prev_vals[pid]
                noise_std = 15 * np.sqrt(1 - r**2)
                val = r * base + rng.normal(0, noise_std)
            else:
                val = rng.normal(100, 15)

            prev_vals[pid] = val
            rows.append({
                "player_id": pid,
                "player_name": f"Player {i}",
                "season": season,
                "half": 0,  # full season
                "dropbacks": 200,
                "wpv_plus": val,
                "cqb": val + rng.normal(0, 3),
                "cpoe_ours": rng.normal(0, 0.04),
                "epa_per_play": rng.normal(0.1, 0.1),
                "cpoe_nfl": rng.normal(0, 0.04),
                "passer_rating": rng.normal(90, 10),
                "any_a": rng.normal(6, 1.5),
                "yards_per_attempt": rng.normal(7, 1),
                "td_rate": rng.normal(0.04, 0.01),
                "int_rate": rng.normal(0.025, 0.01),
            })

    return pd.DataFrame(rows)


class TestBuildConsecutivePairs:
    """Tests for build_consecutive_pairs."""

    def test_correct_pairing(self):
        """QBs present in consecutive seasons should be paired."""
        data = _make_yoy_data(n_qbs=10, seasons=[2022, 2023])
        paired = build_consecutive_pairs(data)
        assert len(paired) == 10
        assert "wpv_plus_n" in paired.columns
        assert "wpv_plus_n1" in paired.columns
        assert "transition" in paired.columns
        assert paired["transition"].iloc[0] == "2022\u21922023"

    def test_missing_season_excluded(self):
        """QB missing from one season should not appear in pairs."""
        data = _make_yoy_data(n_qbs=10, seasons=[2022, 2023])
        # Remove QB0 from 2023
        data = data[~((data["player_id"] == "QB0") & (data["season"] == 2023))]
        paired = build_consecutive_pairs(data)
        assert "QB0" not in paired["player_id"].values

    def test_three_seasons_produce_two_transitions(self):
        """Three consecutive seasons produce two transition pairs per QB."""
        data = _make_yoy_data(n_qbs=5, seasons=[2021, 2022, 2023])
        paired = build_consecutive_pairs(data)
        transitions = paired["transition"].unique()
        assert len(transitions) == 2
        assert "2021\u21922022" in transitions
        assert "2022\u21922023" in transitions
        # Each QB appears twice (once per transition)
        per_qb = paired.groupby("player_id").size()
        assert (per_qb == 2).all()

    def test_uses_only_full_season(self):
        """Half-season rows (half != 0) should be ignored."""
        data = _make_yoy_data(n_qbs=5, seasons=[2022, 2023])
        # Add half-season rows (should be ignored)
        extra = data.copy()
        extra["half"] = 1
        data = pd.concat([data, extra], ignore_index=True)
        paired = build_consecutive_pairs(data)
        # Should still be 5 pairs (only full-season data)
        assert len(paired) == 5

    def test_known_correlation(self):
        """Synthetic data with known r should produce approximate correlation."""
        from scipy.stats import pearsonr
        data = _make_yoy_data(n_qbs=50, seasons=[2022, 2023], r=0.8)
        paired = build_consecutive_pairs(data)
        r, _ = pearsonr(paired["wpv_plus_n"], paired["wpv_plus_n1"])
        # Should be close to 0.8 (but with noise from finite sample)
        assert 0.5 < r < 1.0
