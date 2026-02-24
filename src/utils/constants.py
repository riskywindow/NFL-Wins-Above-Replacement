"""Enums and constants used across the Gridiron Metrics codebase."""

from enum import Enum


class OutcomeBucket(str, Enum):
    """Outcome bucket tags assigned to every classified play."""

    INCOMP = "INCOMP"
    THROWAWAY = "THROWAWAY"
    SHORT_COMP = "SHORT_COMP"
    MED_COMP = "MED_COMP"
    DEEP_COMP = "DEEP_COMP"
    TD_SHORT = "TD_SHORT"
    TD_DEEP = "TD_DEEP"
    INT = "INT"
    SACK_FULL = "SACK_FULL"
    SACK_HALF = "SACK_HALF"
    SCRAMBLE_POS = "SCRAMBLE_POS"
    SCRAMBLE_NEG = "SCRAMBLE_NEG"
    PENALTY_OFF = "PENALTY_OFF"
    RUSH_SHORT = "RUSH_SHORT"
    RUSH_MED = "RUSH_MED"
    RUSH_LONG = "RUSH_LONG"
    FUMBLE = "FUMBLE"


class PlayType(str, Enum):
    """Play type values from nflverse PBP data."""

    PASS = "pass"
    RUN = "run"
    QB_SCRAMBLE = "qb_scramble"


class PassDepth(str, Enum):
    """Categorical pass depth buckets for CPOE model features."""

    BEHIND = "behind"
    SHORT = "short"
    MEDIUM = "medium"
    DEEP = "deep"


class PassDirection(str, Enum):
    """Pass direction from nflverse pass_location field."""

    LEFT = "left"
    MIDDLE = "middle"
    RIGHT = "right"


# Scoring values for next-score weight calibration
NEXT_SCORE_VALUES = {
    "offensive_td": 7,
    "field_goal": 3,
    "defensive_td": -7,
    "safety": -2,
    "no_score": 0,
}

# Passing-related outcome buckets (used for wPV_pass)
PASSING_BUCKETS = {
    OutcomeBucket.INCOMP,
    OutcomeBucket.THROWAWAY,
    OutcomeBucket.SHORT_COMP,
    OutcomeBucket.MED_COMP,
    OutcomeBucket.DEEP_COMP,
    OutcomeBucket.TD_SHORT,
    OutcomeBucket.TD_DEEP,
    OutcomeBucket.INT,
    OutcomeBucket.SACK_FULL,
    OutcomeBucket.SACK_HALF,
    OutcomeBucket.SCRAMBLE_POS,
    OutcomeBucket.SCRAMBLE_NEG,
    OutcomeBucket.PENALTY_OFF,
}

# Rushing-related outcome buckets (used for wPV_rush)
RUSHING_BUCKETS = {
    OutcomeBucket.RUSH_SHORT,
    OutcomeBucket.RUSH_MED,
    OutcomeBucket.RUSH_LONG,
    OutcomeBucket.FUMBLE,
}
