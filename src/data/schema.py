"""Column name constants and type validators for nflverse PBP data.

Every reference to a nflverse column name in the codebase should go through
this module. Never hardcode raw strings like "air_yards" elsewhere.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class PBPColumns:
    """nflverse play-by-play column name constants."""

    # Play identification
    PLAY_ID: str = "play_id"
    GAME_ID: str = "game_id"
    DRIVE: str = "drive"
    FIXED_DRIVE: str = "fixed_drive"
    FIXED_DRIVE_RESULT: str = "fixed_drive_result"

    # Play type and description
    PLAY_TYPE: str = "play_type"
    PLAY_TYPE_NFL: str = "play_type_nfl"
    DESC: str = "desc"

    # Player attribution
    PASSER_PLAYER_ID: str = "passer_player_id"
    PASSER_PLAYER_NAME: str = "passer_player_name"
    RUSHER_PLAYER_ID: str = "rusher_player_id"
    RUSHER_PLAYER_NAME: str = "rusher_player_name"
    RECEIVER_PLAYER_ID: str = "receiver_player_id"
    RECEIVER_PLAYER_NAME: str = "receiver_player_name"

    # Outcome fields
    COMPLETE_PASS: str = "complete_pass"
    INTERCEPTION: str = "interception"
    TOUCHDOWN: str = "touchdown"
    SACK: str = "sack"
    FUMBLE: str = "fumble"
    FUMBLE_LOST: str = "fumble_lost"
    QB_SCRAMBLE: str = "qb_scramble"
    QB_HIT: str = "qb_hit"

    # Yardage fields
    AIR_YARDS: str = "air_yards"
    YARDS_AFTER_CATCH: str = "yards_after_catch"
    YARDS_GAINED: str = "yards_gained"
    PASSING_YARDS: str = "passing_yards"
    RUSHING_YARDS: str = "rushing_yards"

    # Pass detail
    PASS_LOCATION: str = "pass_location"
    PASS_LENGTH: str = "pass_length"

    # Situational
    DOWN: str = "down"
    YDSTOGO: str = "ydstogo"
    YARDLINE_100: str = "yardline_100"
    QUARTER: str = "qtr"
    HALF_SECONDS_REMAINING: str = "half_seconds_remaining"
    GAME_SECONDS_REMAINING: str = "game_seconds_remaining"

    # Score and game state
    SCORE_DIFFERENTIAL: str = "score_differential"
    WP: str = "wp"
    EP: str = "ep"
    EPA: str = "epa"
    CPOE: str = "cpoe"
    POSTEAM_SCORE: str = "posteam_score"
    DEFTEAM_SCORE: str = "defteam_score"

    # Team identification
    POSTEAM: str = "posteam"
    DEFTEAM: str = "defteam"
    HOME_TEAM: str = "home_team"
    AWAY_TEAM: str = "away_team"

    # Temporal
    SEASON: str = "season"
    WEEK: str = "week"
    SEASON_TYPE: str = "season_type"
    GAME_DATE: str = "game_date"

    # Penalty
    PENALTY: str = "penalty"
    PENALTY_TYPE: str = "penalty_type"
    PENALTY_YARDS: str = "penalty_yards"
    PENALTY_TEAM: str = "penalty_team"

    # Play action / special
    IS_PLAY_ACTION: str = "is_play_action"
    QB_KNEEL: str = "qb_kneel"
    QB_SPIKE: str = "qb_spike"

    # Scoring detail
    TD_TEAM: str = "td_team"
    SP: str = "sp"  # scoring play indicator

    # Next-score calibration fields
    POSTEAM_SCORE_POST: str = "posteam_score_post"
    DEFTEAM_SCORE_POST: str = "defteam_score_post"

    # ID field (nflverse unique)
    OLD_GAME_ID: str = "old_game_id"


# Singleton instance — import this throughout the codebase
COL = PBPColumns()


# Expected dtypes for key columns after cleaning
EXPECTED_DTYPES: dict[str, str] = {
    COL.AIR_YARDS: "float64",
    COL.YARDS_AFTER_CATCH: "float64",
    COL.YARDS_GAINED: "float64",
    COL.DOWN: "float64",  # float because of nulls
    COL.YDSTOGO: "float64",
    COL.WP: "float64",
    COL.EP: "float64",
    COL.EPA: "float64",
    COL.COMPLETE_PASS: "float64",
    COL.INTERCEPTION: "float64",
    COL.TOUCHDOWN: "float64",
    COL.SACK: "float64",
    COL.FUMBLE_LOST: "float64",
    COL.QB_HIT: "float64",
    COL.SCORE_DIFFERENTIAL: "float64",
    COL.SEASON: "int64",
    COL.WEEK: "int64",
}


# Derived column names (added by our pipeline)
class DerivedColumns:
    """Column names created by our feature engineering pipeline."""

    OUTCOME_BUCKET: str = "outcome_bucket"
    IS_GARBAGE_TIME: str = "is_garbage_time"
    IS_SCREEN: str = "is_screen"
    UNDER_PRESSURE: str = "under_pressure"
    PASS_DEPTH_BUCKET: str = "pass_depth_bucket"
    AIR_YARDS_VALUE: str = "air_yards_value"
    SEASON_HALF: str = "season_half"
    OPPONENT_ID: str = "opponent_id"
    NEXT_SCORE_VALUE: str = "next_score_value"
    IS_THROWAWAY: str = "is_throwaway"

    # Tier 2 derived columns
    AIR_YARDS_SQUARED: str = "air_yards_squared"
    CPOE_PRED: str = "cpoe_pred"
    CPOE_VALUE: str = "cpoe_value"
    OUTCOME_BUCKET_AIR: str = "outcome_bucket_air"
    WPV_AIR: str = "wpv_air"

    # xYAC model columns (Tier 2 partial YAC credit)
    EXPECTED_YAC: str = "expected_yac"
    QB_CREDITED_YARDS: str = "qb_credited_yards"


DCOL = DerivedColumns()
