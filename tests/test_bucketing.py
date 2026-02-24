"""Tests for play classification / bucketing logic."""

import pandas as pd
import pytest

from src.data.schema import COL
from src.features.bucketing import classify_play, _is_throwaway
from src.utils.config import load_weights_config
from src.utils.constants import OutcomeBucket


@pytest.fixture
def bucket_cfg():
    """Load the default bucket configuration."""
    return load_weights_config().buckets


def _make_play(**kwargs) -> pd.Series:
    """Create a mock play row with sensible defaults."""
    defaults = {
        COL.PLAY_TYPE: "pass",
        COL.COMPLETE_PASS: 0,
        COL.INTERCEPTION: 0,
        COL.TOUCHDOWN: 0,
        COL.SACK: 0,
        COL.FUMBLE_LOST: 0,
        COL.QB_SCRAMBLE: 0,
        COL.QB_HIT: 0,
        COL.AIR_YARDS: 10.0,
        COL.YARDS_GAINED: 0,
        COL.YARDS_AFTER_CATCH: 0,
        COL.PASS_LOCATION: "middle",
    }
    defaults.update(kwargs)
    return pd.Series(defaults)


class TestThrowawayDetection:
    def test_throwaway_sideline_zero_air_yards(self):
        assert _is_throwaway(air_yards=-1.0, pass_location="right", yards_gained=0) is True

    def test_not_throwaway_positive_air_yards(self):
        assert _is_throwaway(air_yards=5.0, pass_location="right", yards_gained=0) is False

    def test_not_throwaway_middle(self):
        assert _is_throwaway(air_yards=-1.0, pass_location="middle", yards_gained=0) is False

    def test_not_throwaway_with_yards(self):
        assert _is_throwaway(air_yards=-1.0, pass_location="left", yards_gained=5) is False

    def test_not_throwaway_null_air_yards(self):
        assert _is_throwaway(air_yards=None, pass_location="left", yards_gained=0) is False

    def test_throwaway_zero_air_yards_left(self):
        assert _is_throwaway(air_yards=0.0, pass_location="left", yards_gained=0) is True


class TestClassifyPassPlays:
    def test_short_completion(self, bucket_cfg):
        play = _make_play(complete_pass=1, air_yards=3.0)
        assert classify_play(play, bucket_cfg) == OutcomeBucket.SHORT_COMP

    def test_medium_completion(self, bucket_cfg):
        play = _make_play(complete_pass=1, air_yards=10.0)
        assert classify_play(play, bucket_cfg) == OutcomeBucket.MED_COMP

    def test_deep_completion(self, bucket_cfg):
        play = _make_play(complete_pass=1, air_yards=25.0)
        assert classify_play(play, bucket_cfg) == OutcomeBucket.DEEP_COMP

    def test_completion_at_short_boundary(self, bucket_cfg):
        play = _make_play(complete_pass=1, air_yards=5.0)
        assert classify_play(play, bucket_cfg) == OutcomeBucket.SHORT_COMP

    def test_completion_at_medium_boundary(self, bucket_cfg):
        play = _make_play(complete_pass=1, air_yards=15.0)
        assert classify_play(play, bucket_cfg) == OutcomeBucket.MED_COMP

    def test_td_short(self, bucket_cfg):
        play = _make_play(complete_pass=1, touchdown=1, air_yards=5.0)
        assert classify_play(play, bucket_cfg) == OutcomeBucket.TD_SHORT

    def test_td_deep(self, bucket_cfg):
        play = _make_play(complete_pass=1, touchdown=1, air_yards=30.0)
        assert classify_play(play, bucket_cfg) == OutcomeBucket.TD_DEEP

    def test_td_at_deep_boundary(self, bucket_cfg):
        """air_yards == 11 should be TD_DEEP (td_deep_min = 11)."""
        play = _make_play(complete_pass=1, touchdown=1, air_yards=11.0)
        assert classify_play(play, bucket_cfg) == OutcomeBucket.TD_DEEP

    def test_td_just_below_deep_boundary(self, bucket_cfg):
        play = _make_play(complete_pass=1, touchdown=1, air_yards=10.0)
        assert classify_play(play, bucket_cfg) == OutcomeBucket.TD_SHORT

    def test_interception(self, bucket_cfg):
        play = _make_play(interception=1)
        assert classify_play(play, bucket_cfg) == OutcomeBucket.INT

    def test_sack_defaults_to_half(self, bucket_cfg):
        play = _make_play(sack=1, yards_gained=-7)
        assert classify_play(play, bucket_cfg) == OutcomeBucket.SACK_HALF

    def test_sack_fumble(self, bucket_cfg):
        play = _make_play(sack=1, fumble_lost=1)
        assert classify_play(play, bucket_cfg) == OutcomeBucket.FUMBLE

    def test_incompletion(self, bucket_cfg):
        play = _make_play(complete_pass=0, air_yards=10.0, pass_location="middle")
        assert classify_play(play, bucket_cfg) == OutcomeBucket.INCOMP

    def test_throwaway_classified(self, bucket_cfg):
        play = _make_play(
            complete_pass=0, air_yards=-1.0,
            pass_location="right", yards_gained=0,
        )
        assert classify_play(play, bucket_cfg) == OutcomeBucket.THROWAWAY

    def test_null_air_yards_completion(self, bucket_cfg):
        """Completion with null air_yards should default to SHORT_COMP."""
        play = _make_play(complete_pass=1, air_yards=None)
        assert classify_play(play, bucket_cfg) == OutcomeBucket.SHORT_COMP

    def test_scramble_positive(self, bucket_cfg):
        play = _make_play(
            **{COL.QB_SCRAMBLE: 1, COL.YARDS_GAINED: 8}
        )
        assert classify_play(play, bucket_cfg) == OutcomeBucket.SCRAMBLE_POS

    def test_scramble_negative(self, bucket_cfg):
        play = _make_play(
            **{COL.QB_SCRAMBLE: 1, COL.YARDS_GAINED: 0}
        )
        assert classify_play(play, bucket_cfg) == OutcomeBucket.SCRAMBLE_NEG

    def test_scramble_positive_run_playtype(self, bucket_cfg):
        """nflverse tags scrambles as play_type='run' — should still classify."""
        play = _make_play(
            **{COL.PLAY_TYPE: "run", COL.QB_SCRAMBLE: 1, COL.YARDS_GAINED: 8}
        )
        assert classify_play(play, bucket_cfg) == OutcomeBucket.SCRAMBLE_POS

    def test_scramble_fumble(self, bucket_cfg):
        play = _make_play(
            **{COL.QB_SCRAMBLE: 1, COL.FUMBLE_LOST: 1, COL.YARDS_GAINED: 5}
        )
        assert classify_play(play, bucket_cfg) == OutcomeBucket.FUMBLE

    def test_pass_fumble_non_sack(self, bucket_cfg):
        play = _make_play(complete_pass=1, fumble_lost=1, air_yards=10.0)
        assert classify_play(play, bucket_cfg) == OutcomeBucket.FUMBLE


class TestClassifyRunPlays:
    def test_rush_short(self, bucket_cfg):
        play = _make_play(
            **{COL.PLAY_TYPE: "run", COL.YARDS_GAINED: 2}
        )
        assert classify_play(play, bucket_cfg) == OutcomeBucket.RUSH_SHORT

    def test_rush_medium(self, bucket_cfg):
        play = _make_play(
            **{COL.PLAY_TYPE: "run", COL.YARDS_GAINED: 5}
        )
        assert classify_play(play, bucket_cfg) == OutcomeBucket.RUSH_MED

    def test_rush_long(self, bucket_cfg):
        play = _make_play(
            **{COL.PLAY_TYPE: "run", COL.YARDS_GAINED: 15}
        )
        assert classify_play(play, bucket_cfg) == OutcomeBucket.RUSH_LONG

    def test_rush_at_short_boundary(self, bucket_cfg):
        play = _make_play(
            **{COL.PLAY_TYPE: "run", COL.YARDS_GAINED: 3}
        )
        assert classify_play(play, bucket_cfg) == OutcomeBucket.RUSH_SHORT

    def test_rush_at_medium_boundary(self, bucket_cfg):
        play = _make_play(
            **{COL.PLAY_TYPE: "run", COL.YARDS_GAINED: 8}
        )
        assert classify_play(play, bucket_cfg) == OutcomeBucket.RUSH_MED

    def test_rush_fumble(self, bucket_cfg):
        play = _make_play(
            **{COL.PLAY_TYPE: "run", COL.FUMBLE_LOST: 1}
        )
        assert classify_play(play, bucket_cfg) == OutcomeBucket.FUMBLE

    def test_rush_td(self, bucket_cfg):
        play = _make_play(
            **{COL.PLAY_TYPE: "run", COL.YARDS_GAINED: 1, COL.TOUCHDOWN: 1}
        )
        assert classify_play(play, bucket_cfg) == OutcomeBucket.RUSH_LONG

    def test_rush_negative_yards(self, bucket_cfg):
        play = _make_play(
            **{COL.PLAY_TYPE: "run", COL.YARDS_GAINED: -3}
        )
        assert classify_play(play, bucket_cfg) == OutcomeBucket.RUSH_SHORT
