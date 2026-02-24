"""Tests for YAC stripping (src/tier2/yac_strip.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.schema import COL, DCOL
from src.utils.config import BucketConfig, CQBConfig
from src.utils.constants import OutcomeBucket
from src.tier2.yac_strip import strip_yac, strip_yac_full, compute_wpv_air


def _make_bucket_cfg() -> BucketConfig:
    return BucketConfig(
        short_comp_max=5,
        med_comp_max=15,
        td_deep_min=11,
        rush_short_max=3,
        rush_med_max=8,
        scramble_pos_min=1,
    )


def _make_cqb_cfg(**overrides) -> CQBConfig:
    defaults = dict(
        cpoe_weight=0.15,
        exclude_screens=True,
        exclude_garbage_time=True,
        min_dropbacks=10,
        yac_method="full",
        pressure_adjustment=False,
        formula_version="v2",
    )
    defaults.update(overrides)
    return CQBConfig(**defaults)


def _make_completion(
    yards_gained: float,
    yards_after_catch: float,
    air_yards: float | None = None,
    touchdown: int = 0,
) -> pd.DataFrame:
    """Create a single-row completion DataFrame."""
    if air_yards is None:
        air_yards = yards_gained - yards_after_catch
    return pd.DataFrame([{
        COL.PLAY_TYPE: "pass",
        COL.COMPLETE_PASS: 1.0,
        COL.SACK: 0.0,
        COL.TOUCHDOWN: float(touchdown),
        COL.AIR_YARDS: air_yards,
        COL.YARDS_GAINED: yards_gained,
        COL.YARDS_AFTER_CATCH: yards_after_catch,
        DCOL.AIR_YARDS_VALUE: yards_gained - yards_after_catch,
        DCOL.OUTCOME_BUCKET: OutcomeBucket.DEEP_COMP,
        DCOL.IS_SCREEN: 0,
        DCOL.UNDER_PRESSURE: 0,
        COL.PASSER_PLAYER_ID: "QB1",
        COL.PASSER_PLAYER_NAME: "Test QB",
        COL.SEASON: 2024,
    }])


class TestYACStripping:
    """Tests for strip_yac_full() — full YAC stripping (v1 behavior)."""

    def test_40_yard_comp_with_35_yac_bucketed_by_5_air_yards(self):
        """A 40-yard completion with 35 YAC should be SHORT_COMP (5 air yards)."""
        df = _make_completion(yards_gained=40, yards_after_catch=35)
        # Original bucket would be DEEP_COMP based on 40 total yards
        df[DCOL.OUTCOME_BUCKET] = OutcomeBucket.DEEP_COMP

        result = strip_yac_full(df, _make_bucket_cfg(), _make_cqb_cfg())
        assert result[DCOL.OUTCOME_BUCKET_AIR].iloc[0] == OutcomeBucket.SHORT_COMP

    def test_incompletions_unchanged(self):
        """Incompletions should not be affected by YAC stripping."""
        df = pd.DataFrame([{
            COL.PLAY_TYPE: "pass",
            COL.COMPLETE_PASS: 0.0,
            COL.SACK: 0.0,
            COL.TOUCHDOWN: 0.0,
            COL.AIR_YARDS: 15.0,
            COL.YARDS_GAINED: 0.0,
            COL.YARDS_AFTER_CATCH: 0.0,
            DCOL.AIR_YARDS_VALUE: 0.0,
            DCOL.OUTCOME_BUCKET: OutcomeBucket.INCOMP,
            DCOL.IS_SCREEN: 0,
            DCOL.UNDER_PRESSURE: 0,
            COL.PASSER_PLAYER_ID: "QB1",
            COL.PASSER_PLAYER_NAME: "Test QB",
            COL.SEASON: 2024,
        }])

        result = strip_yac_full(df, _make_bucket_cfg(), _make_cqb_cfg())
        assert result[DCOL.OUTCOME_BUCKET_AIR].iloc[0] == OutcomeBucket.INCOMP

    def test_screen_passes_excluded_when_configured(self):
        """Screen passes (air_yards <= 0) should be excluded when config says so."""
        df = _make_completion(yards_gained=15, yards_after_catch=18, air_yards=-3)
        df[DCOL.IS_SCREEN] = 1

        result = strip_yac_full(df, _make_bucket_cfg(), _make_cqb_cfg(exclude_screens=True))
        assert pd.isna(result[DCOL.OUTCOME_BUCKET_AIR].iloc[0])

    def test_screen_passes_kept_when_not_excluded(self):
        """Screen passes should be kept (rebucketed) when exclude_screens=False."""
        df = _make_completion(yards_gained=15, yards_after_catch=18, air_yards=-3)
        df[DCOL.IS_SCREEN] = 0  # Not flagged as screen for bucket purposes
        # air_yards_value = 15 - 18 = -3, which is <= short_comp_max (5)

        result = strip_yac_full(df, _make_bucket_cfg(), _make_cqb_cfg(exclude_screens=False))
        assert result[DCOL.OUTCOME_BUCKET_AIR].notna().iloc[0]

    def test_medium_completion_reclassified(self):
        """A completion with 12 air yards should be MED_COMP."""
        df = _make_completion(yards_gained=25, yards_after_catch=13)
        # air_yards_value = 25 - 13 = 12 -> MED_COMP (6-15)
        df[DCOL.OUTCOME_BUCKET] = OutcomeBucket.DEEP_COMP

        result = strip_yac_full(df, _make_bucket_cfg(), _make_cqb_cfg())
        assert result[DCOL.OUTCOME_BUCKET_AIR].iloc[0] == OutcomeBucket.MED_COMP

    def test_deep_completion_stays_deep(self):
        """A completion with 20 air yards stays DEEP_COMP."""
        df = _make_completion(yards_gained=25, yards_after_catch=5)
        # air_yards_value = 25 - 5 = 20 -> DEEP_COMP (> 15)
        df[DCOL.OUTCOME_BUCKET] = OutcomeBucket.DEEP_COMP

        result = strip_yac_full(df, _make_bucket_cfg(), _make_cqb_cfg())
        assert result[DCOL.OUTCOME_BUCKET_AIR].iloc[0] == OutcomeBucket.DEEP_COMP

    def test_td_deep_by_air_yards(self):
        """A TD with 15 air yards should be TD_DEEP (>= td_deep_min 11)."""
        df = _make_completion(yards_gained=25, yards_after_catch=10, touchdown=1)
        # air_yards_value = 25 - 10 = 15 -> TD_DEEP
        df[DCOL.OUTCOME_BUCKET] = OutcomeBucket.TD_DEEP

        result = strip_yac_full(df, _make_bucket_cfg(), _make_cqb_cfg())
        assert result[DCOL.OUTCOME_BUCKET_AIR].iloc[0] == OutcomeBucket.TD_DEEP

    def test_td_short_by_air_yards(self):
        """A TD with 5 air yards should be TD_SHORT (< td_deep_min 11)."""
        df = _make_completion(yards_gained=30, yards_after_catch=25, touchdown=1)
        # air_yards_value = 30 - 25 = 5 -> TD_SHORT
        df[DCOL.OUTCOME_BUCKET] = OutcomeBucket.TD_DEEP

        result = strip_yac_full(df, _make_bucket_cfg(), _make_cqb_cfg())
        assert result[DCOL.OUTCOME_BUCKET_AIR].iloc[0] == OutcomeBucket.TD_SHORT

    def test_sack_unchanged(self):
        """Sacks should not be affected by YAC stripping."""
        df = pd.DataFrame([{
            COL.PLAY_TYPE: "pass",
            COL.COMPLETE_PASS: 0.0,
            COL.SACK: 1.0,
            COL.TOUCHDOWN: 0.0,
            COL.AIR_YARDS: np.nan,
            COL.YARDS_GAINED: -5.0,
            COL.YARDS_AFTER_CATCH: 0.0,
            DCOL.AIR_YARDS_VALUE: -5.0,
            DCOL.OUTCOME_BUCKET: OutcomeBucket.SACK_HALF,
            DCOL.IS_SCREEN: 0,
            DCOL.UNDER_PRESSURE: 1,
            COL.PASSER_PLAYER_ID: "QB1",
            COL.PASSER_PLAYER_NAME: "Test QB",
            COL.SEASON: 2024,
        }])

        result = strip_yac_full(df, _make_bucket_cfg(), _make_cqb_cfg())
        assert result[DCOL.OUTCOME_BUCKET_AIR].iloc[0] == OutcomeBucket.SACK_HALF


class TestStripYACDispatcher:
    """Tests for the strip_yac() dispatcher with yac_method config."""

    def test_full_method_preserved(self):
        """yac_method='full' should behave identically to the old strip_yac."""
        df = _make_completion(yards_gained=40, yards_after_catch=35)
        df[DCOL.OUTCOME_BUCKET] = OutcomeBucket.DEEP_COMP

        result = strip_yac(df, _make_bucket_cfg(), _make_cqb_cfg(yac_method="full"))
        assert result[DCOL.OUTCOME_BUCKET_AIR].iloc[0] == OutcomeBucket.SHORT_COMP

    def test_none_method_no_change(self):
        """yac_method='none' should keep original buckets."""
        df = _make_completion(yards_gained=40, yards_after_catch=35)
        df[DCOL.OUTCOME_BUCKET] = OutcomeBucket.DEEP_COMP

        result = strip_yac(
            df, _make_bucket_cfg(),
            _make_cqb_cfg(yac_method="none", exclude_screens=False)
        )
        assert result[DCOL.OUTCOME_BUCKET_AIR].iloc[0] == OutcomeBucket.DEEP_COMP


class TestComputeWPVAir:
    """Tests for compute_wpv_air()."""

    def test_basic_wpv_air_computation(self):
        """Verify wPV_air uses air buckets, not original buckets."""
        # Create two completions: one short by air, one deep
        rows = []
        for i in range(20):
            rows.append({
                DCOL.OUTCOME_BUCKET_AIR: OutcomeBucket.SHORT_COMP,
                COL.PASSER_PLAYER_ID: "QB1",
                COL.PASSER_PLAYER_NAME: "Short QB",
                COL.SEASON: 2024,
            })
        for i in range(20):
            rows.append({
                DCOL.OUTCOME_BUCKET_AIR: OutcomeBucket.DEEP_COMP,
                COL.PASSER_PLAYER_ID: "QB2",
                COL.PASSER_PLAYER_NAME: "Deep QB",
                COL.SEASON: 2024,
            })
        df = pd.DataFrame(rows)

        weight_lookup = {
            OutcomeBucket.SHORT_COMP: 0.320,
            OutcomeBucket.DEEP_COMP: 0.447,
        }

        result = compute_wpv_air(df, weight_lookup, min_dropbacks=10)
        assert len(result) == 2

        deep_qb = result[result["player_id"] == "QB2"]
        short_qb = result[result["player_id"] == "QB1"]
        assert deep_qb["wpv_air"].iloc[0] > short_qb["wpv_air"].iloc[0]
