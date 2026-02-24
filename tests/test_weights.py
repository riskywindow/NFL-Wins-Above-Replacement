"""Tests for the weight calibration engine and normalization math."""

import pandas as pd
import numpy as np
import pytest

from src.data.schema import COL, DCOL
from src.tier1.calibrate_weights import calibrate_weights, _assign_next_score_value
from src.tier1.normalize import normalize_weights, compute_wpv_plus
from src.utils.config import load_weights_config
from src.utils.constants import OutcomeBucket


@pytest.fixture
def weights_cfg():
    return load_weights_config()


def _make_synthetic_plays(n_per_bucket: int = 100) -> pd.DataFrame:
    """Create a synthetic dataset with known drive results for testing.

    Sets up plays with specific outcome_buckets and fixed_drive_results
    so we can verify the calibration produces expected weights.
    """
    rows = []
    # TD_DEEP plays: all drives end in Touchdown -> weight should be +7
    for _ in range(n_per_bucket):
        rows.append({
            COL.SEASON: 2024,
            DCOL.OUTCOME_BUCKET: OutcomeBucket.TD_DEEP,
            COL.FIXED_DRIVE_RESULT: "Touchdown",
        })
    # INT plays: all drives end in Opp touchdown -> weight should be -7
    for _ in range(n_per_bucket):
        rows.append({
            COL.SEASON: 2024,
            DCOL.OUTCOME_BUCKET: OutcomeBucket.INT,
            COL.FIXED_DRIVE_RESULT: "Opp touchdown",
        })
    # SHORT_COMP plays: half end in FG, half end in nothing -> weight should be +1.5
    for i in range(n_per_bucket):
        result = "Field goal" if i < n_per_bucket // 2 else "Punt"
        rows.append({
            COL.SEASON: 2024,
            DCOL.OUTCOME_BUCKET: OutcomeBucket.SHORT_COMP,
            COL.FIXED_DRIVE_RESULT: result,
        })
    # INCOMP plays: all end in Punt -> weight should be 0
    for _ in range(n_per_bucket):
        rows.append({
            COL.SEASON: 2024,
            DCOL.OUTCOME_BUCKET: OutcomeBucket.INCOMP,
            COL.FIXED_DRIVE_RESULT: "Punt",
        })

    return pd.DataFrame(rows)


class TestNextScoreAssignment:
    def test_touchdown_maps_to_7(self):
        df = pd.DataFrame({COL.FIXED_DRIVE_RESULT: ["Touchdown"]})
        result = _assign_next_score_value(df)
        assert result[DCOL.NEXT_SCORE_VALUE].iloc[0] == 7

    def test_field_goal_maps_to_3(self):
        df = pd.DataFrame({COL.FIXED_DRIVE_RESULT: ["Field goal"]})
        result = _assign_next_score_value(df)
        assert result[DCOL.NEXT_SCORE_VALUE].iloc[0] == 3

    def test_opp_touchdown_maps_to_neg7(self):
        df = pd.DataFrame({COL.FIXED_DRIVE_RESULT: ["Opp touchdown"]})
        result = _assign_next_score_value(df)
        assert result[DCOL.NEXT_SCORE_VALUE].iloc[0] == -7

    def test_safety_maps_to_neg2(self):
        df = pd.DataFrame({COL.FIXED_DRIVE_RESULT: ["Safety"]})
        result = _assign_next_score_value(df)
        assert result[DCOL.NEXT_SCORE_VALUE].iloc[0] == -2

    def test_punt_maps_to_0(self):
        df = pd.DataFrame({COL.FIXED_DRIVE_RESULT: ["Punt"]})
        result = _assign_next_score_value(df)
        assert result[DCOL.NEXT_SCORE_VALUE].iloc[0] == 0


class TestCalibrateWeights:
    def test_known_weights_from_synthetic_data(self, weights_cfg):
        plays = _make_synthetic_plays(n_per_bucket=200)
        weight_table = calibrate_weights(plays, weights_cfg)

        # Convert to lookup
        weights = dict(zip(weight_table["bucket"], weight_table["weight_raw"]))

        # TD_DEEP: all drives are TDs -> +7.0
        assert weights[OutcomeBucket.TD_DEEP] == pytest.approx(7.0, abs=0.01)

        # INT: all drives are Opp TD -> -7.0
        assert weights[OutcomeBucket.INT] == pytest.approx(-7.0, abs=0.01)

        # SHORT_COMP: half FG (+3), half Punt (0) -> +1.5
        assert weights[OutcomeBucket.SHORT_COMP] == pytest.approx(1.5, abs=0.01)

        # INCOMP: all Punt -> 0.0
        assert weights[OutcomeBucket.INCOMP] == pytest.approx(0.0, abs=0.01)

    def test_sample_counts(self, weights_cfg):
        plays = _make_synthetic_plays(n_per_bucket=150)
        weight_table = calibrate_weights(plays, weights_cfg)
        for _, row in weight_table.iterrows():
            assert row["n_plays"] == 150

    def test_low_sample_flagged(self, weights_cfg):
        """Buckets with fewer than min_bucket_sample should be flagged."""
        plays = _make_synthetic_plays(n_per_bucket=50)
        weight_table = calibrate_weights(plays, weights_cfg)
        # Default min_bucket_sample is 100, our n=50 so all should be insufficient
        assert (weight_table["sufficient_sample"] == False).all()


class TestNormalization:
    def test_normalization_scales_to_target(self, weights_cfg):
        plays = _make_synthetic_plays(n_per_bucket=200)
        weight_table = calibrate_weights(plays, weights_cfg)
        normalized = normalize_weights(weight_table, plays, weights_cfg)
        assert "weight_normalized" in normalized.columns
        assert "scale_factor" in normalized.columns

    def test_wpv_plus_at_average(self):
        """A player at league average should have wPV+ = 100."""
        assert compute_wpv_plus(0.320, 0.320) == pytest.approx(100.0)

    def test_wpv_plus_above_average(self):
        """A player 10% above average -> wPV+ = 110."""
        assert compute_wpv_plus(0.352, 0.320) == pytest.approx(110.0)

    def test_wpv_plus_below_average(self):
        """A player 10% below average -> wPV+ = 90."""
        assert compute_wpv_plus(0.288, 0.320) == pytest.approx(90.0)

    def test_wpv_plus_zero_league_avg(self):
        """If league average is 0, should return 100 (avoid division by zero)."""
        assert compute_wpv_plus(0.5, 0.0) == 100.0
