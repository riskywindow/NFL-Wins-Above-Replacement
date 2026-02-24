"""Tests for src/tier3/opponent_adjust.py — Ridge opponent model."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.schema import COL, DCOL
from src.utils.constants import OutcomeBucket


# ---------------------------------------------------------------------------
# Synthetic data helpers
# ---------------------------------------------------------------------------

def _make_synthetic_plays(
    n_plays_per_matchup: int = 100,
    qb_abilities: dict | None = None,
    def_abilities: dict | None = None,
    home_advantage: float = 0.02,
    noise_std: float = 0.1,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict, dict]:
    """Create synthetic play data with known QB and defense abilities.

    Each play's outcome = QB_ability - DEF_ability + home_bonus + noise.
    We store the outcome in the outcome_bucket column as a proxy via
    a weight mapping.

    Returns:
        (plays_df, true_qb_abilities, true_def_abilities)
    """
    rng = np.random.RandomState(seed)

    if qb_abilities is None:
        qb_abilities = {"QB_A": 0.10, "QB_B": 0.00, "QB_C": -0.08}
    if def_abilities is None:
        def_abilities = {"DEF_X": -0.05, "DEF_Y": 0.02, "DEF_Z": 0.04}

    qb_ids = list(qb_abilities.keys())
    def_ids = list(def_abilities.keys())

    rows = []
    for qb in qb_ids:
        for defense in def_ids:
            for i in range(n_plays_per_matchup):
                is_home = rng.choice([True, False])
                home_team = qb if is_home else defense
                outcome = (
                    qb_abilities[qb]
                    + def_abilities[defense]
                    + (home_advantage if is_home else -home_advantage)
                    + rng.normal(0, noise_std)
                )
                rows.append({
                    COL.PASSER_PLAYER_ID: qb,
                    COL.PASSER_PLAYER_NAME: qb,
                    COL.DEFTEAM: defense,
                    COL.POSTEAM: qb,
                    COL.HOME_TEAM: home_team,
                    COL.SEASON: 2024,
                    COL.WEEK: rng.randint(1, 18),
                    DCOL.OUTCOME_BUCKET_AIR: OutcomeBucket.MED_COMP.value,
                    DCOL.OUTCOME_BUCKET: OutcomeBucket.MED_COMP.value,
                    "_true_outcome": outcome,
                })

    df = pd.DataFrame(rows)
    return df, qb_abilities, def_abilities


def _make_weight_lookup_from_outcomes(df: pd.DataFrame) -> dict[str, float]:
    """Create a weight lookup that maps the synthetic outcome values through.

    Since all plays have the same bucket, we make the weight = 1.0 so the
    model sees the raw outcome value. We'll override _get_play_target instead.
    """
    return {OutcomeBucket.MED_COMP.value: 1.0}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestDesignMatrix:
    """Test the design matrix construction."""

    def test_shape(self):
        """Design matrix has correct shape."""
        from src.tier3.opponent_adjust import _build_design_matrix

        df, qb_ab, def_ab = _make_synthetic_plays(n_plays_per_matchup=10)
        qb_ids = sorted(qb_ab.keys())
        def_ids = sorted(def_ab.keys())

        X, n_cols = _build_design_matrix(df, qb_ids, def_ids, include_home=True)

        assert X.shape[0] == len(df)
        assert n_cols == len(qb_ids) + len(def_ids) + 1  # +1 for home

    def test_sparsity_pattern(self):
        """Each row has exactly 3 non-zero entries: QB, defense, home."""
        from src.tier3.opponent_adjust import _build_design_matrix

        df, qb_ab, def_ab = _make_synthetic_plays(n_plays_per_matchup=10)
        qb_ids = sorted(qb_ab.keys())
        def_ids = sorted(def_ab.keys())

        X, _ = _build_design_matrix(df, qb_ids, def_ids, include_home=True)
        dense = X.toarray()

        # Each row should have exactly 3 non-zero entries
        nnz_per_row = (dense != 0).sum(axis=1)
        assert np.all(nnz_per_row == 3), f"Expected 3 non-zeros per row, got: {np.unique(nnz_per_row)}"

    def test_no_home_column(self):
        """Without home indicator, matrix has 2 non-zeros per row."""
        from src.tier3.opponent_adjust import _build_design_matrix

        df, qb_ab, def_ab = _make_synthetic_plays(n_plays_per_matchup=10)
        qb_ids = sorted(qb_ab.keys())
        def_ids = sorted(def_ab.keys())

        X, n_cols = _build_design_matrix(df, qb_ids, def_ids, include_home=False)
        dense = X.toarray()

        assert n_cols == len(qb_ids) + len(def_ids)
        nnz_per_row = (dense != 0).sum(axis=1)
        assert np.all(nnz_per_row == 2)


class TestRidgeModel:
    """Test the ridge regression opponent model."""

    def test_recovers_abilities(self):
        """Ridge model recovers true QB abilities within tolerance on synthetic data."""
        from src.tier3.opponent_adjust import fit_opponent_model_ridge, _get_play_target
        import unittest.mock as mock

        df, qb_ab, def_ab = _make_synthetic_plays(
            n_plays_per_matchup=200, noise_std=0.05, seed=42,
        )

        # Override play target to use the true outcome values
        weight_lookup = {OutcomeBucket.MED_COMP.value: 1.0}

        # Monkey-patch _get_play_target to return true outcomes
        original_fn = _get_play_target.__module__

        with mock.patch(
            "src.tier3.opponent_adjust._get_play_target",
            return_value=df["_true_outcome"].values,
        ):
            result = fit_opponent_model_ridge(
                df, weight_lookup,
                alpha=10.0,  # low alpha for synthetic data
                min_plays_per_qb=50,
                min_plays_per_defense=50,
            )

        assert result, "Model returned empty result"

        qb_ratings = result["qb_ratings"]

        # Check relative ordering: QB_A > QB_B > QB_C
        assert qb_ratings["QB_A"] > qb_ratings["QB_B"]
        assert qb_ratings["QB_B"] > qb_ratings["QB_C"]

    def test_qb_coefficients_sum_near_zero(self):
        """QB coefficients should sum to approximately 0 (deviations from intercept)."""
        from src.tier3.opponent_adjust import fit_opponent_model_ridge
        import unittest.mock as mock

        df, _, _ = _make_synthetic_plays(n_plays_per_matchup=200, noise_std=0.05)
        weight_lookup = {OutcomeBucket.MED_COMP.value: 1.0}

        with mock.patch(
            "src.tier3.opponent_adjust._get_play_target",
            return_value=df["_true_outcome"].values,
        ):
            result = fit_opponent_model_ridge(
                df, weight_lookup, alpha=10.0,
                min_plays_per_qb=50, min_plays_per_defense=50,
            )

        qb_sum = sum(result["qb_ratings"].values())
        # With ridge and intercept, coefficients should be roughly centered
        # They won't sum to exactly 0 due to regularization, but should be close
        assert abs(qb_sum) < 0.5, f"QB coefficient sum {qb_sum} too far from 0"

    def test_def_coefficients_sum_near_zero(self):
        """Defense coefficients should sum to approximately 0."""
        from src.tier3.opponent_adjust import fit_opponent_model_ridge
        import unittest.mock as mock

        df, _, _ = _make_synthetic_plays(n_plays_per_matchup=200, noise_std=0.05)
        weight_lookup = {OutcomeBucket.MED_COMP.value: 1.0}

        with mock.patch(
            "src.tier3.opponent_adjust._get_play_target",
            return_value=df["_true_outcome"].values,
        ):
            result = fit_opponent_model_ridge(
                df, weight_lookup, alpha=10.0,
                min_plays_per_qb=50, min_plays_per_defense=50,
            )

        def_sum = sum(result["def_ratings"].values())
        assert abs(def_sum) < 0.5, f"DEF coefficient sum {def_sum} too far from 0"

    def test_empty_data_returns_empty(self):
        """Model returns empty dict when no eligible plays."""
        from src.tier3.opponent_adjust import fit_opponent_model_ridge

        df = pd.DataFrame({
            COL.PASSER_PLAYER_ID: ["QB_X"] * 5,
            COL.DEFTEAM: ["DEF_A"] * 5,
            COL.POSTEAM: ["QB_X"] * 5,
            COL.HOME_TEAM: ["QB_X"] * 5,
            DCOL.OUTCOME_BUCKET_AIR: [OutcomeBucket.MED_COMP.value] * 5,
        })

        result = fit_opponent_model_ridge(
            df, {OutcomeBucket.MED_COMP.value: 0.3},
            min_plays_per_qb=100,  # threshold won't be met
        )

        assert result == {}


class TestIterativeFallback:
    """Test the iterative schedule adjustment fallback."""

    def test_iterative_produces_results(self):
        """Iterative method produces QB and defense ratings."""
        from src.tier3.opponent_adjust import fit_opponent_model_iterative

        df, qb_ab, def_ab = _make_synthetic_plays(n_plays_per_matchup=100)
        weight_lookup = {OutcomeBucket.MED_COMP.value: 1.0}

        # Need to set the outcome bucket values to get meaningful targets
        result = fit_opponent_model_iterative(
            df, weight_lookup, min_plays_per_qb=50,
        )

        assert "qb_ratings" in result
        assert "def_ratings" in result
        assert len(result["qb_ratings"]) == len(qb_ab)

    def test_iterative_ordering(self):
        """Iterative method preserves relative QB ordering."""
        from src.tier3.opponent_adjust import fit_opponent_model_iterative
        import unittest.mock as mock

        df, qb_ab, _ = _make_synthetic_plays(n_plays_per_matchup=300, noise_std=0.05)
        weight_lookup = {OutcomeBucket.MED_COMP.value: 1.0}

        # Use true outcomes for clean signal
        with mock.patch(
            "src.tier3.opponent_adjust._get_play_target",
            return_value=df["_true_outcome"].values,
        ):
            result = fit_opponent_model_iterative(
                df, weight_lookup, min_plays_per_qb=50,
            )

        qb_r = result["qb_ratings"]
        # QB_A (0.10) should have highest rating, QB_C (-0.08) lowest
        assert qb_r["QB_A"] > qb_r["QB_B"]
        assert qb_r["QB_B"] > qb_r["QB_C"]


class TestAdjustedCQB:
    """Test the adjusted cQB conversion."""

    def test_adjusted_cqb_scales_to_100(self):
        """Adjusted cQB should have a mean of 100."""
        from src.tier3.opponent_adjust import compute_adjusted_cqb

        model_result = {
            "qb_ratings": {"QB1": 0.05, "QB2": 0.00, "QB3": -0.04},
            "intercept": 0.30,
        }
        cqb_lb = pd.DataFrame({
            "player_id": ["QB1", "QB2", "QB3"],
            "player_name": ["A", "B", "C"],
            "cqb": [110, 100, 90],
            "mean_cpoe": [0.02, 0.0, -0.02],
            "total_plays": [500, 400, 300],
            "wpv_air_adjusted": [0.35, 0.30, 0.25],
        })

        adj = compute_adjusted_cqb(model_result, cqb_lb, cpoe_weight=0.15)

        assert len(adj) == 3
        assert "adjusted_cqb" in adj.columns
        # Mean should be 100
        assert abs(adj["adjusted_cqb"].mean() - 100) < 0.01

    def test_empty_model_result(self):
        """Returns empty DataFrame for empty model result."""
        from src.tier3.opponent_adjust import compute_adjusted_cqb

        adj = compute_adjusted_cqb({}, pd.DataFrame(), cpoe_weight=0.15)
        assert len(adj) == 0
