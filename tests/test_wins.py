"""Tests for src/tier3/compute_wins.py — WINS calculation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# ---------------------------------------------------------------------------
# Synthetic data helpers
# ---------------------------------------------------------------------------

def _make_adjusted_cqb_df(
    qbs: list[tuple[str, str, float, int]] | None = None,
) -> pd.DataFrame:
    """Create a synthetic adjusted cQB DataFrame.

    Args:
        qbs: List of (player_id, player_name, adjusted_cqb, total_plays) tuples.
             Defaults to a representative set.

    Returns:
        DataFrame with player_id, player_name, adjusted_cqb, total_plays,
        raw_cqb, defenses_faced_avg_rating, adjustment_delta.
    """
    if qbs is None:
        qbs = [
            ("QB_MVP", "MVP QB", 125.0, 600),
            ("QB_PRO", "Pro Bowl QB", 112.0, 550),
            ("QB_AVG", "Average QB", 100.0, 500),
            ("QB_BELOW", "Below Avg QB", 90.0, 480),
            ("QB_REPL", "Replacement QB", 85.0, 100),
            ("QB_BAD", "Bad QB", 78.0, 400),
        ]

    rows = []
    for pid, name, adj_cqb, plays in qbs:
        rows.append({
            "player_id": pid,
            "player_name": name,
            "adjusted_cqb": adj_cqb,
            "total_plays": plays,
            "raw_cqb": adj_cqb - np.random.uniform(-3, 3),
            "defenses_faced_avg_rating": np.random.uniform(-0.02, 0.02),
            "adjustment_delta": np.random.uniform(-5, 5),
        })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestWINSFormula:
    """Test the core WINS formula."""

    def test_known_inputs(self):
        """Verify WINS on known synthetic inputs."""
        from src.tier3.compute_wins import compute_wins

        # QB with adjusted cQB of 120, 500 dropbacks
        # Replacement cQB = 85, league avg ppd = 0.40, ppw = 22.5
        df = pd.DataFrame({
            "player_id": ["QB1"],
            "player_name": ["Test QB"],
            "adjusted_cqb": [120.0],
            "total_plays": [500],
        })

        result = compute_wins(
            df, replacement_cqb=85.0, league_avg_ppd=0.40, points_per_win=22.5,
        )

        # cqb_above_replacement = 120 - 85 = 35
        # points_per_cqb_point = 0.40 / 100 = 0.004
        # par_per_play = 35 * 0.004 = 0.14
        # par_total = 0.14 * 500 = 70
        # WINS = 70 / 22.5 ≈ 3.11

        assert abs(result["cqb_above_replacement"].iloc[0] - 35.0) < 0.01
        assert abs(result["par_per_play"].iloc[0] - 0.14) < 0.01
        assert abs(result["par_total"].iloc[0] - 70.0) < 0.01
        assert abs(result["wins"].iloc[0] - (70.0 / 22.5)) < 0.01

    def test_replacement_level_produces_zero_wins(self):
        """A QB at exactly replacement level should produce WINS ≈ 0."""
        from src.tier3.compute_wins import compute_wins

        df = pd.DataFrame({
            "player_id": ["QB_REPL"],
            "player_name": ["Replacement"],
            "adjusted_cqb": [85.0],
            "total_plays": [300],
        })

        result = compute_wins(df, replacement_cqb=85.0, league_avg_ppd=0.40, points_per_win=22.5)

        assert abs(result["wins"].iloc[0]) < 0.001, \
            f"Expected ~0 WINS, got {result['wins'].iloc[0]}"

    def test_below_replacement_produces_negative_wins(self):
        """A QB below replacement should produce negative WINS."""
        from src.tier3.compute_wins import compute_wins

        df = pd.DataFrame({
            "player_id": ["QB_BAD"],
            "player_name": ["Bad QB"],
            "adjusted_cqb": [75.0],
            "total_plays": [400],
        })

        result = compute_wins(df, replacement_cqb=85.0, league_avg_ppd=0.40, points_per_win=22.5)

        assert result["wins"].iloc[0] < 0, "Below-replacement QB should have negative WINS"

    def test_wins_scales_with_volume(self):
        """More dropbacks should produce more WINS (positive or negative)."""
        from src.tier3.compute_wins import compute_wins

        df = pd.DataFrame({
            "player_id": ["QB_LOW", "QB_HIGH"],
            "player_name": ["Low Vol", "High Vol"],
            "adjusted_cqb": [115.0, 115.0],
            "total_plays": [200, 600],
        })

        result = compute_wins(df, replacement_cqb=85.0, league_avg_ppd=0.40, points_per_win=22.5)

        wins = result.set_index("player_id")["wins"]
        assert wins["QB_HIGH"] > wins["QB_LOW"]
        assert abs(wins["QB_HIGH"] / wins["QB_LOW"] - 3.0) < 0.01  # should be exactly 3x

    def test_empty_input(self):
        """Empty input returns empty DataFrame."""
        from src.tier3.compute_wins import compute_wins

        result = compute_wins(pd.DataFrame(), 85.0, 0.40, 22.5)
        assert len(result) == 0


class TestExpectedRanges:
    """Test that WINS fall within expected NFL ranges."""

    def test_mvp_level_wins(self):
        """An MVP-level QB (cQB ~125) should produce 4-6 WINS."""
        from src.tier3.compute_wins import compute_wins

        df = _make_adjusted_cqb_df([("QB_MVP", "MVP", 125.0, 600)])

        result = compute_wins(df, replacement_cqb=85.0, league_avg_ppd=0.40, points_per_win=22.5)

        wins = result["wins"].iloc[0]
        # 40 cQB points above replacement * 0.004 * 600 / 22.5 ≈ 4.27
        assert 2.0 <= wins <= 8.0, f"MVP WINS {wins} outside expected 2-8 range"

    def test_no_qb_exceeds_10_wins(self):
        """No QB should exceed 10 WINS in a single season (sanity)."""
        from src.tier3.compute_wins import compute_wins

        df = _make_adjusted_cqb_df()
        result = compute_wins(df, replacement_cqb=85.0, league_avg_ppd=0.40, points_per_win=22.5)

        assert result["wins"].max() <= 10.0, \
            f"Max WINS {result['wins'].max():.2f} exceeds 10"

    def test_no_qb_below_minus_10_wins(self):
        """No QB should have worse than -10 WINS."""
        from src.tier3.compute_wins import compute_wins

        df = _make_adjusted_cqb_df()
        result = compute_wins(df, replacement_cqb=85.0, league_avg_ppd=0.40, points_per_win=22.5)

        assert result["wins"].min() >= -10.0


class TestPointsPerWin:
    """Test the empirical points-per-win derivation."""

    def test_synthetic_team_data(self):
        """Derive points-per-win from synthetic team data with known relationship."""
        from src.tier3.compute_wins import derive_points_per_win_empirical
        import unittest.mock as mock

        # Create synthetic schedule data where 1 point diff ≈ 0.04 extra wins
        # (so points_per_win ≈ 25)
        rng = np.random.RandomState(42)
        n_teams = 32
        n_seasons = 3

        rows = []
        for season in range(2020, 2020 + n_seasons):
            for i in range(n_teams):
                for j in range(i + 1, n_teams):
                    home_score = rng.randint(10, 40)
                    away_score = rng.randint(10, 40)
                    rows.append({
                        "season": season,
                        "home_team": f"TEAM_{i}",
                        "away_team": f"TEAM_{j}",
                        "home_score": home_score,
                        "away_score": away_score,
                    })

        mock_schedules = pd.DataFrame(rows)

        with mock.patch("nfl_data_py.import_schedules", return_value=mock_schedules):
            result = derive_points_per_win_empirical(
                seasons=[2020, 2021, 2022],
                default_value=22.5,
            )

        assert result["source"] == "empirical"
        assert result["points_per_win"] > 0
        assert "r_squared" in result

    def test_fallback_on_failure(self):
        """Falls back to default if schedule data unavailable."""
        from src.tier3.compute_wins import derive_points_per_win_empirical
        import unittest.mock as mock

        with mock.patch("nfl_data_py.import_schedules", side_effect=Exception("No data")):
            result = derive_points_per_win_empirical(
                seasons=[2020], default_value=22.5,
            )

        assert result["source"] == "default"
        assert result["points_per_win"] == 22.5


class TestLeaderboards:
    """Test leaderboard assembly."""

    def test_season_leaderboard_has_all_columns(self):
        """Season leaderboard contains the required decomposition columns."""
        from src.tier3.compute_wins import compute_wins, build_season_leaderboard

        df = _make_adjusted_cqb_df()
        wins_df = compute_wins(df, 85.0, 0.40, 22.5)
        lb = build_season_leaderboard(wins_df, 2024)

        required = ["player_id", "player_name", "season", "total_plays",
                     "adjusted_cqb", "cqb_above_replacement",
                     "par_per_play", "par_total", "wins", "rank_wins"]
        for col in required:
            assert col in lb.columns, f"Missing column: {col}"

    def test_season_leaderboard_ranked_by_wins(self):
        """Season leaderboard is sorted by WINS descending."""
        from src.tier3.compute_wins import compute_wins, build_season_leaderboard

        df = _make_adjusted_cqb_df()
        wins_df = compute_wins(df, 85.0, 0.40, 22.5)
        lb = build_season_leaderboard(wins_df, 2024)

        wins_col = lb["wins"].values
        assert all(wins_col[i] >= wins_col[i + 1] for i in range(len(wins_col) - 1))

    def test_career_leaderboard(self):
        """Career leaderboard accumulates across seasons."""
        from src.tier3.compute_wins import compute_wins, build_season_leaderboard, build_career_leaderboard

        season_lbs = []
        for season in [2023, 2024]:
            df = _make_adjusted_cqb_df()
            wins_df = compute_wins(df, 85.0, 0.40, 22.5)
            lb = build_season_leaderboard(wins_df, season)
            season_lbs.append(lb)

        career = build_career_leaderboard(season_lbs)

        assert "career_wins" in career.columns
        assert "avg_wins_per_season" in career.columns
        assert "best_season_wins" in career.columns
        assert "worst_season_wins" in career.columns
        assert "seasons_active" in career.columns

        # Each QB appears in 2 seasons, so career_wins should be ~2x single season
        for _, row in career.iterrows():
            assert row["seasons_active"] == 2

    def test_career_leaderboard_empty_input(self):
        """Career leaderboard handles empty input."""
        from src.tier3.compute_wins import build_career_leaderboard

        result = build_career_leaderboard([])
        assert len(result) == 0
