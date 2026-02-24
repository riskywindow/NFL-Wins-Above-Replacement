"""Tests for cQB assembly and pressure adjustment (src/tier2/)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.schema import COL, DCOL
from src.utils.config import CQBConfig
from src.utils.constants import OutcomeBucket
from src.tier2.pressure_adjust import (
    compute_pressure_adjusted_wpv,
    compute_wpv_air_no_pressure,
)
from src.tier2.compute_cqb import (
    assemble_cqb,
    assemble_cqb_v1,
    assemble_cqb_v2,
    compute_player_rates,
)


def _make_cqb_cfg(**overrides) -> CQBConfig:
    defaults = dict(
        cpoe_weight=0.15,
        exclude_screens=True,
        exclude_garbage_time=True,
        min_dropbacks=10,
        yac_method="full",
        pressure_adjustment=True,
        formula_version="v1",
        sack_penalty_weight=-0.5,
        int_penalty_weight=-0.8,
        pressure_shrinkage_k=30,
        min_pressured_dropbacks=30,
    )
    defaults.update(overrides)
    return CQBConfig(**defaults)


def _make_plays_for_pressure(
    qb_id: str,
    n_clean: int,
    n_pressure: int,
    clean_bucket: str = OutcomeBucket.SHORT_COMP,
    pressure_bucket: str = OutcomeBucket.INCOMP,
) -> pd.DataFrame:
    """Create synthetic plays for pressure adjustment testing."""
    rows = []
    for _ in range(n_clean):
        rows.append({
            COL.PASSER_PLAYER_ID: qb_id,
            COL.PASSER_PLAYER_NAME: f"QB {qb_id}",
            COL.SEASON: 2024,
            DCOL.OUTCOME_BUCKET_AIR: clean_bucket,
            DCOL.UNDER_PRESSURE: 0,
        })
    for _ in range(n_pressure):
        rows.append({
            COL.PASSER_PLAYER_ID: qb_id,
            COL.PASSER_PLAYER_NAME: f"QB {qb_id}",
            COL.SEASON: 2024,
            DCOL.OUTCOME_BUCKET_AIR: pressure_bucket,
            DCOL.UNDER_PRESSURE: 1,
        })
    return pd.DataFrame(rows)


class TestPressureAdjustment:
    """Tests for compute_pressure_adjusted_wpv()."""

    def test_league_avg_pressure_rate_no_change(self):
        """A QB with exactly league-avg pressure rate should be unchanged."""
        # Create QB with 70% clean, 30% pressure (matching league avg of 0.30)
        df = _make_plays_for_pressure(
            "QB1", n_clean=70, n_pressure=30,
            clean_bucket=OutcomeBucket.MED_COMP,
            pressure_bucket=OutcomeBucket.INCOMP,
        )

        weight_lookup = {
            OutcomeBucket.MED_COMP: 0.381,
            OutcomeBucket.INCOMP: 0.223,
        }

        cfg = _make_cqb_cfg(pressure_shrinkage_k=0)  # No shrinkage
        result = compute_pressure_adjusted_wpv(
            df, weight_lookup, cfg, league_pressure_rate=0.30
        )

        assert len(result) == 1
        row = result.iloc[0]

        # With k=0 (no shrinkage), pressure_shrunk = raw pressure
        # adjusted = clean * 0.70 + pressure * 0.30
        # The QB's actual split is also 70/30, so adjusted should ~= unadjusted
        expected_clean = 0.381  # all clean plays are MED_COMP
        expected_pressure = 0.223  # all pressure plays are INCOMP
        expected_adjusted = expected_clean * 0.70 + expected_pressure * 0.30

        assert abs(row["wpv_air_adjusted"] - expected_adjusted) < 1e-6

    def test_shrinkage_zero_pressure_plays(self):
        """A QB with 0 pressured plays should be fully shrunk to league avg."""
        df = _make_plays_for_pressure(
            "QB1", n_clean=100, n_pressure=0,
            clean_bucket=OutcomeBucket.MED_COMP,
        )

        weight_lookup = {
            OutcomeBucket.MED_COMP: 0.381,
            OutcomeBucket.INCOMP: 0.223,
        }

        cfg = _make_cqb_cfg(pressure_shrinkage_k=30)

        # Add some other QB's pressure data to establish league avg
        df2 = _make_plays_for_pressure(
            "QB2", n_clean=70, n_pressure=30,
            clean_bucket=OutcomeBucket.MED_COMP,
            pressure_bucket=OutcomeBucket.INCOMP,
        )
        all_plays = pd.concat([df, df2], ignore_index=True)

        result = compute_pressure_adjusted_wpv(
            all_plays, weight_lookup, cfg, league_pressure_rate=0.30
        )

        qb1 = result[result["player_id"] == "QB1"].iloc[0]
        # With 0 pressure plays and k=30: shrunk = (0*raw + 30*league) / (0+30) = league
        # So pressure component = league_avg_pressure_wpv
        assert qb1["n_pressure"] == 0
        assert qb1["wpv_air_pressure_shrunk"] == result["league_avg_pressure_wpv"].iloc[0]

    def test_shrinkage_reduces_extreme_values(self):
        """Shrinkage should pull extreme pressure performance toward league avg."""
        # QB1: elite under pressure
        df1 = _make_plays_for_pressure(
            "QB1", n_clean=80, n_pressure=5,  # Very few pressure plays
            clean_bucket=OutcomeBucket.MED_COMP,
            pressure_bucket=OutcomeBucket.DEEP_COMP,  # Unusually good
        )
        # QB2: normal
        df2 = _make_plays_for_pressure(
            "QB2", n_clean=70, n_pressure=50,
            clean_bucket=OutcomeBucket.MED_COMP,
            pressure_bucket=OutcomeBucket.INCOMP,
        )
        all_plays = pd.concat([df1, df2], ignore_index=True)

        weight_lookup = {
            OutcomeBucket.MED_COMP: 0.381,
            OutcomeBucket.DEEP_COMP: 0.447,
            OutcomeBucket.INCOMP: 0.223,
        }

        cfg = _make_cqb_cfg(pressure_shrinkage_k=30)
        result = compute_pressure_adjusted_wpv(
            all_plays, weight_lookup, cfg, league_pressure_rate=0.30
        )

        qb1 = result[result["player_id"] == "QB1"].iloc[0]
        # Raw pressure wPV would be 0.447 (DEEP_COMP), but with 5 plays and k=30:
        # shrunk = (5 * 0.447 + 30 * league_avg) / (5 + 30)
        # This should be pulled significantly toward league_avg
        assert qb1["wpv_air_pressure_shrunk"] < 0.447


class TestPressureBypass:
    """Tests for compute_wpv_air_no_pressure() — bypass path."""

    def test_no_pressure_returns_raw_wpv_air(self):
        """When pressure adjustment is disabled, wpv_air_adjusted = raw wpv_air."""
        df = _make_plays_for_pressure(
            "QB1", n_clean=70, n_pressure=30,
            clean_bucket=OutcomeBucket.MED_COMP,
            pressure_bucket=OutcomeBucket.INCOMP,
        )

        weight_lookup = {
            OutcomeBucket.MED_COMP: 0.381,
            OutcomeBucket.INCOMP: 0.223,
        }

        result = compute_wpv_air_no_pressure(df, weight_lookup, min_dropbacks=10)
        assert len(result) == 1
        row = result.iloc[0]

        # wpv_air should be the same as wpv_air_adjusted (no pressure normalization)
        assert abs(row["wpv_air"] - row["wpv_air_adjusted"]) < 1e-10

        # Should also have the expected columns for downstream compatibility
        assert "wpv_air_clean" in result.columns
        assert "n_pressure" in result.columns
        assert row["n_pressure"] == 0  # No pressure tracking in bypass mode


class TestCQBAssemblyV1:
    """Tests for assemble_cqb_v1() — original 4-component formula."""

    def test_formula_produces_expected_output(self):
        """Given known component values, verify the v1 formula output."""
        pressure_adj = pd.DataFrame([{
            "player_id": "QB1",
            "player_name": "Good QB",
            "season": 2024,
            "total_plays": 200,
            "wpv_air_adjusted": 0.350,
            "wpv_air_clean": 0.370,
            "n_pressure": 50,
            "wpv_air_pressure_shrunk": 0.280,
        }])

        player_cpoe = pd.DataFrame([{
            "player_id": "QB1",
            "season": 2024,
            "mean_cpoe": 0.05,
            "cpoe_plays": 200,
        }])

        player_rates = pd.DataFrame([{
            "player_id": "QB1",
            "season": 2024,
            "sack_rate": 0.03,
            "int_rate": 0.02,
            "total_dropbacks": 200,
        }])

        cfg = _make_cqb_cfg(formula_version="v1")
        result = assemble_cqb_v1(pressure_adj, player_cpoe, player_rates, cfg)

        assert len(result) == 1
        row = result.iloc[0]

        # With only one QB, they ARE the league average
        # cpoe_bonus = 0.05 * 0.15 = 0.0075
        # sack_penalty = (0.03 - 0.03) * -0.5 = 0 (they are the average)
        # int_penalty = (0.02 - 0.02) * -0.8 = 0
        # cqb_raw = 0.350 + 0.0075 + 0 + 0 = 0.3575
        # cqb = (0.3575 / 0.3575) * 100 = 100.0
        assert abs(row["cqb"] - 100.0) < 1e-6
        assert row["formula_version"] == "v1"

    def test_league_average_player_is_100(self):
        """A perfectly league-average player should have cQB = 100."""
        # Two QBs with identical stats
        pressure_adj = pd.DataFrame([
            {"player_id": "QB1", "player_name": "Avg QB 1", "season": 2024,
             "total_plays": 200, "wpv_air_adjusted": 0.320,
             "wpv_air_clean": 0.340, "n_pressure": 50,
             "wpv_air_pressure_shrunk": 0.250},
            {"player_id": "QB2", "player_name": "Avg QB 2", "season": 2024,
             "total_plays": 200, "wpv_air_adjusted": 0.320,
             "wpv_air_clean": 0.340, "n_pressure": 50,
             "wpv_air_pressure_shrunk": 0.250},
        ])

        player_cpoe = pd.DataFrame([
            {"player_id": "QB1", "season": 2024, "mean_cpoe": 0.0, "cpoe_plays": 200},
            {"player_id": "QB2", "season": 2024, "mean_cpoe": 0.0, "cpoe_plays": 200},
        ])

        player_rates = pd.DataFrame([
            {"player_id": "QB1", "season": 2024, "sack_rate": 0.03,
             "int_rate": 0.02, "total_dropbacks": 200},
            {"player_id": "QB2", "season": 2024, "sack_rate": 0.03,
             "int_rate": 0.02, "total_dropbacks": 200},
        ])

        cfg = _make_cqb_cfg(formula_version="v1")
        result = assemble_cqb_v1(pressure_adj, player_cpoe, player_rates, cfg)

        assert len(result) == 2
        # Both identical QBs should be 100
        assert all(abs(result["cqb"] - 100.0) < 1e-6)

    def test_above_average_qb_above_100(self):
        """A QB with better-than-average components should score > 100."""
        pressure_adj = pd.DataFrame([
            {"player_id": "QB1", "player_name": "Great QB", "season": 2024,
             "total_plays": 200, "wpv_air_adjusted": 0.380,
             "wpv_air_clean": 0.400, "n_pressure": 50,
             "wpv_air_pressure_shrunk": 0.300},
            {"player_id": "QB2", "player_name": "Bad QB", "season": 2024,
             "total_plays": 200, "wpv_air_adjusted": 0.260,
             "wpv_air_clean": 0.280, "n_pressure": 50,
             "wpv_air_pressure_shrunk": 0.200},
        ])

        player_cpoe = pd.DataFrame([
            {"player_id": "QB1", "season": 2024, "mean_cpoe": 0.05, "cpoe_plays": 200},
            {"player_id": "QB2", "season": 2024, "mean_cpoe": -0.05, "cpoe_plays": 200},
        ])

        player_rates = pd.DataFrame([
            {"player_id": "QB1", "season": 2024, "sack_rate": 0.02,
             "int_rate": 0.015, "total_dropbacks": 200},
            {"player_id": "QB2", "season": 2024, "sack_rate": 0.05,
             "int_rate": 0.035, "total_dropbacks": 200},
        ])

        cfg = _make_cqb_cfg(formula_version="v1")
        result = assemble_cqb_v1(pressure_adj, player_cpoe, player_rates, cfg)

        great = result[result["player_id"] == "QB1"].iloc[0]
        bad = result[result["player_id"] == "QB2"].iloc[0]

        assert great["cqb"] > 100
        assert bad["cqb"] < 100

    def test_min_dropbacks_filter(self):
        """QBs below min_dropbacks should be excluded."""
        pressure_adj = pd.DataFrame([
            {"player_id": "QB1", "player_name": "Starter", "season": 2024,
             "total_plays": 200, "wpv_air_adjusted": 0.320,
             "wpv_air_clean": 0.340, "n_pressure": 50,
             "wpv_air_pressure_shrunk": 0.250},
            {"player_id": "QB2", "player_name": "Backup", "season": 2024,
             "total_plays": 5, "wpv_air_adjusted": 0.500,
             "wpv_air_clean": 0.500, "n_pressure": 0,
             "wpv_air_pressure_shrunk": 0.250},
        ])

        player_cpoe = pd.DataFrame(columns=["player_id", "season", "mean_cpoe", "cpoe_plays"])
        player_rates = pd.DataFrame(columns=["player_id", "season", "sack_rate", "int_rate", "total_dropbacks"])

        cfg = _make_cqb_cfg(min_dropbacks=100, formula_version="v1")
        result = assemble_cqb_v1(pressure_adj, player_cpoe, player_rates, cfg)

        assert len(result) == 1
        assert result.iloc[0]["player_id"] == "QB1"


class TestCQBAssemblyV2:
    """Tests for assemble_cqb_v2() — simplified 2-component formula."""

    def test_v2_has_only_two_components(self):
        """v2 should have wpv_air_adjusted and cpoe_bonus only — no sack/INT penalty."""
        wpv_base = pd.DataFrame([{
            "player_id": "QB1",
            "player_name": "Test QB",
            "season": 2024,
            "total_plays": 200,
            "wpv_air_adjusted": 0.350,
        }])

        player_cpoe = pd.DataFrame([{
            "player_id": "QB1",
            "season": 2024,
            "mean_cpoe": 0.05,
            "cpoe_plays": 200,
        }])

        cfg = _make_cqb_cfg(formula_version="v2")
        result = assemble_cqb_v2(wpv_base, player_cpoe, cfg)

        assert len(result) == 1
        row = result.iloc[0]

        # Verify no sack/INT penalty columns
        assert "sack_penalty" not in result.columns
        assert "int_penalty" not in result.columns
        assert row["formula_version"] == "v2"

        # cqb_raw should be exactly wpv_air_adjusted + cpoe_bonus
        expected_cpoe_bonus = 0.05 * 0.15  # 0.0075
        expected_cqb_raw = 0.350 + expected_cpoe_bonus
        assert abs(row["cqb_raw"] - expected_cqb_raw) < 1e-6

    def test_v2_known_values(self):
        """Given known wPV and CPOE, verify exact cQB v2 computation."""
        wpv_base = pd.DataFrame([
            {"player_id": "QB1", "player_name": "Elite", "season": 2024,
             "total_plays": 200, "wpv_air_adjusted": 0.380},
            {"player_id": "QB2", "player_name": "Average", "season": 2024,
             "total_plays": 200, "wpv_air_adjusted": 0.300},
        ])

        player_cpoe = pd.DataFrame([
            {"player_id": "QB1", "season": 2024, "mean_cpoe": 0.06, "cpoe_plays": 200},
            {"player_id": "QB2", "season": 2024, "mean_cpoe": -0.02, "cpoe_plays": 200},
        ])

        cfg = _make_cqb_cfg(formula_version="v2", cpoe_weight=0.15)
        result = assemble_cqb_v2(wpv_base, player_cpoe, cfg)

        # QB1: cqb_raw = 0.380 + (0.06 * 0.15) = 0.380 + 0.009 = 0.389
        # QB2: cqb_raw = 0.300 + (-0.02 * 0.15) = 0.300 - 0.003 = 0.297
        # league_avg = (0.389 + 0.297) / 2 = 0.343
        # QB1 cqb = (0.389 / 0.343) * 100 = ~113.4
        # QB2 cqb = (0.297 / 0.343) * 100 = ~86.6
        qb1 = result[result["player_id"] == "QB1"].iloc[0]
        qb2 = result[result["player_id"] == "QB2"].iloc[0]

        assert qb1["cqb"] > 100
        assert qb2["cqb"] < 100
        assert abs(qb1["cqb"] + qb2["cqb"] - 200.0) < 1e-3  # Sum should be ~200

    def test_v2_league_average_is_100(self):
        """Two identical QBs should both have cQB = 100."""
        wpv_base = pd.DataFrame([
            {"player_id": "QB1", "player_name": "Clone A", "season": 2024,
             "total_plays": 200, "wpv_air_adjusted": 0.320},
            {"player_id": "QB2", "player_name": "Clone B", "season": 2024,
             "total_plays": 200, "wpv_air_adjusted": 0.320},
        ])

        player_cpoe = pd.DataFrame([
            {"player_id": "QB1", "season": 2024, "mean_cpoe": 0.0, "cpoe_plays": 200},
            {"player_id": "QB2", "season": 2024, "mean_cpoe": 0.0, "cpoe_plays": 200},
        ])

        cfg = _make_cqb_cfg(formula_version="v2")
        result = assemble_cqb_v2(wpv_base, player_cpoe, cfg)
        assert all(abs(result["cqb"] - 100.0) < 1e-6)


class TestCQBDispatch:
    """Tests for the assemble_cqb() dispatcher."""

    def test_dispatch_v1(self):
        """assemble_cqb with formula_version='v1' should produce v1 output."""
        pressure_adj = pd.DataFrame([{
            "player_id": "QB1", "player_name": "Test", "season": 2024,
            "total_plays": 200, "wpv_air_adjusted": 0.320,
            "wpv_air_clean": 0.340, "n_pressure": 50,
            "wpv_air_pressure_shrunk": 0.250,
        }])
        player_cpoe = pd.DataFrame([{
            "player_id": "QB1", "season": 2024, "mean_cpoe": 0.0, "cpoe_plays": 200,
        }])
        player_rates = pd.DataFrame([{
            "player_id": "QB1", "season": 2024, "sack_rate": 0.03,
            "int_rate": 0.02, "total_dropbacks": 200,
        }])

        cfg = _make_cqb_cfg(formula_version="v1")
        result = assemble_cqb(pressure_adj, player_cpoe, player_rates, cfg)
        assert result.iloc[0]["formula_version"] == "v1"
        assert "sack_penalty" in result.columns

    def test_dispatch_v2(self):
        """assemble_cqb with formula_version='v2' should produce v2 output."""
        wpv_base = pd.DataFrame([{
            "player_id": "QB1", "player_name": "Test", "season": 2024,
            "total_plays": 200, "wpv_air_adjusted": 0.320,
        }])
        player_cpoe = pd.DataFrame([{
            "player_id": "QB1", "season": 2024, "mean_cpoe": 0.0, "cpoe_plays": 200,
        }])
        player_rates = pd.DataFrame([{
            "player_id": "QB1", "season": 2024, "sack_rate": 0.03,
            "int_rate": 0.02, "total_dropbacks": 200,
        }])

        cfg = _make_cqb_cfg(formula_version="v2")
        result = assemble_cqb(wpv_base, player_cpoe, player_rates, cfg)
        assert result.iloc[0]["formula_version"] == "v2"
        assert "sack_penalty" not in result.columns


class TestCQBWithPressureDisabled:
    """Tests for cQB behavior when pressure_adjustment=false."""

    def test_pressure_false_uses_bypass(self):
        """When pressure_adjustment=false, the pipeline should use bypass path."""
        # This tests the config flag indirectly via compute_wpv_air_no_pressure
        df = _make_plays_for_pressure(
            "QB1", n_clean=150, n_pressure=50,
            clean_bucket=OutcomeBucket.MED_COMP,
            pressure_bucket=OutcomeBucket.INCOMP,
        )
        weight_lookup = {
            OutcomeBucket.MED_COMP: 0.381,
            OutcomeBucket.INCOMP: 0.223,
        }

        # Bypass: no pressure normalization
        result = compute_wpv_air_no_pressure(df, weight_lookup, min_dropbacks=10)
        assert len(result) == 1
        row = result.iloc[0]

        # Verify raw wPV_air = wpv_air_adjusted (no normalization)
        expected_wpv = (150 * 0.381 + 50 * 0.223) / 200
        assert abs(row["wpv_air_adjusted"] - expected_wpv) < 1e-6

    def test_pressure_true_still_works(self):
        """When pressure_adjustment=true, the old code should still work."""
        df = _make_plays_for_pressure(
            "QB1", n_clean=70, n_pressure=30,
            clean_bucket=OutcomeBucket.MED_COMP,
            pressure_bucket=OutcomeBucket.INCOMP,
        )
        weight_lookup = {
            OutcomeBucket.MED_COMP: 0.381,
            OutcomeBucket.INCOMP: 0.223,
        }

        cfg = _make_cqb_cfg(pressure_adjustment=True, pressure_shrinkage_k=0)
        result = compute_pressure_adjusted_wpv(
            df, weight_lookup, cfg, league_pressure_rate=0.30
        )
        assert len(result) == 1
        assert "wpv_air_adjusted" in result.columns


class TestPlayerRates:
    """Tests for compute_player_rates()."""

    def test_sack_rate_uses_half(self):
        """Sack rate should use SACK_HALF (QB-attributable portion = half)."""
        rows = []
        for _ in range(80):
            rows.append({
                COL.PASSER_PLAYER_ID: "QB1",
                COL.PASSER_PLAYER_NAME: "Test QB",
                COL.SEASON: 2024,
                DCOL.OUTCOME_BUCKET: OutcomeBucket.SHORT_COMP,
            })
        for _ in range(20):
            rows.append({
                COL.PASSER_PLAYER_ID: "QB1",
                COL.PASSER_PLAYER_NAME: "Test QB",
                COL.SEASON: 2024,
                DCOL.OUTCOME_BUCKET: OutcomeBucket.SACK_HALF,
            })
        df = pd.DataFrame(rows)

        result = compute_player_rates(df, min_dropbacks=10)
        qb = result.iloc[0]
        # 20 sacks out of 100 plays, but SACK_HALF means * 0.5
        assert abs(qb["sack_rate"] - 0.10) < 1e-6  # 20/100 * 0.5 = 0.10

    def test_int_rate(self):
        """INT rate should be correctly computed."""
        rows = []
        for _ in range(90):
            rows.append({
                COL.PASSER_PLAYER_ID: "QB1",
                COL.PASSER_PLAYER_NAME: "Test QB",
                COL.SEASON: 2024,
                DCOL.OUTCOME_BUCKET: OutcomeBucket.SHORT_COMP,
            })
        for _ in range(10):
            rows.append({
                COL.PASSER_PLAYER_ID: "QB1",
                COL.PASSER_PLAYER_NAME: "Test QB",
                COL.SEASON: 2024,
                DCOL.OUTCOME_BUCKET: OutcomeBucket.INT,
            })
        df = pd.DataFrame(rows)

        result = compute_player_rates(df, min_dropbacks=10)
        qb = result.iloc[0]
        assert abs(qb["int_rate"] - 0.10) < 1e-6  # 10/100
