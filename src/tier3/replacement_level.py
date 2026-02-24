"""Replacement level calibration — Tier 3, Component 2.

Identifies "freely available" QB production — the baseline you get from
practice-squad callups, late-round rookies, and emergency starters.

Two methods:
  - "dropback_threshold": QBs with 30–200 dropbacks in a season (spot starters/backups)
  - "draft_capital": Undrafted or rounds 5–7 (requires nflverse roster data)

Output:
    - Replacement-level cQB (expected ~80–88)
    - Replacement-level wPV+ (for future non-QB WINS)
    - Per-season stability diagnostics
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.schema import COL, DCOL
from src.utils.config import project_root
from src.utils.constants import PASSING_BUCKETS

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Replacement population identification
# ---------------------------------------------------------------------------

def identify_replacement_qbs_by_dropbacks(
    cqb_data: pd.DataFrame,
    max_dropbacks: int = 200,
    min_dropbacks: int = 30,
) -> pd.DataFrame:
    """Identify replacement-level QB seasons by dropback count.

    QBs with 30–200 dropbacks are spot starters and backups who got meaningful
    playing time but weren't entrenched starters. This is a crude but effective
    proxy for "freely available" players.

    Args:
        cqb_data: DataFrame with player_id, season, total_plays (dropbacks), cqb.
        max_dropbacks: Upper bound for replacement classification.
        min_dropbacks: Lower bound (must have meaningful sample).

    Returns:
        Subset of cqb_data flagged as replacement-level.
    """
    mask = (
        (cqb_data["total_plays"] >= min_dropbacks)
        & (cqb_data["total_plays"] <= max_dropbacks)
    )
    replacement = cqb_data[mask].copy()
    logger.info(
        f"Replacement population (dropback method): "
        f"{len(replacement)} QB-seasons with {min_dropbacks}–{max_dropbacks} dropbacks"
    )
    return replacement


def identify_replacement_qbs_by_draft(
    cqb_data: pd.DataFrame,
    roster_data: pd.DataFrame,
    min_dropbacks: int = 30,
) -> pd.DataFrame:
    """Identify replacement-level QB seasons by draft capital.

    Flags QBs who were undrafted or drafted in rounds 5–7.
    Requires nflverse roster data with draft_number/draft_round columns.

    Args:
        cqb_data: DataFrame with player_id, season, total_plays, cqb.
        roster_data: nflverse roster data with player IDs and draft info.
        min_dropbacks: Minimum dropbacks for inclusion.

    Returns:
        Subset of cqb_data flagged as replacement-level.
    """
    # nflverse roster columns vary; handle common variants
    if "gsis_id" in roster_data.columns:
        id_col = "gsis_id"
    elif "player_id" in roster_data.columns:
        id_col = "player_id"
    else:
        logger.warning("Cannot find player ID column in roster data, falling back to dropback method")
        return pd.DataFrame()

    # Identify late-round / undrafted players
    roster = roster_data.copy()
    if "draft_round" in roster.columns:
        is_replacement_draft = (
            roster["draft_round"].isna()
            | (roster["draft_round"] >= 5)
        )
    elif "draft_number" in roster.columns:
        # Rounds 5-7 are roughly picks 140+
        is_replacement_draft = (
            roster["draft_number"].isna()
            | (roster["draft_number"] >= 140)
        )
    else:
        logger.warning("No draft info in roster data, falling back to dropback method")
        return pd.DataFrame()

    replacement_ids = set(roster.loc[is_replacement_draft, id_col].unique())

    mask = (
        cqb_data["player_id"].isin(replacement_ids)
        & (cqb_data["total_plays"] >= min_dropbacks)
    )
    replacement = cqb_data[mask].copy()
    logger.info(
        f"Replacement population (draft method): "
        f"{len(replacement)} QB-seasons from late-round/UDFA QBs"
    )
    return replacement


# ---------------------------------------------------------------------------
# Replacement level computation
# ---------------------------------------------------------------------------

def compute_replacement_level(
    cqb_data: pd.DataFrame,
    method: str = "dropback_threshold",
    max_dropbacks: int = 200,
    min_dropbacks: int = 30,
    pool_across_seasons: bool = True,
    roster_data: pd.DataFrame | None = None,
) -> dict:
    """Compute replacement-level cQB and wPV+.

    Args:
        cqb_data: DataFrame with player_id, season, total_plays, cqb.
            May also contain wpv_plus for wPV+ replacement level.
        method: "dropback_threshold" or "draft_capital".
        max_dropbacks: For dropback_threshold method.
        min_dropbacks: Minimum dropbacks for inclusion.
        pool_across_seasons: If True, use all-season average.
        roster_data: nflverse roster data (required for draft_capital method).

    Returns:
        Dict with replacement_cqb, replacement_cqb_std, replacement_wpv_plus,
        n_replacement_seasons, per_season breakdown.
    """
    # Identify replacement population
    if method == "draft_capital" and roster_data is not None:
        replacement = identify_replacement_qbs_by_draft(
            cqb_data, roster_data, min_dropbacks
        )
        if len(replacement) == 0:
            logger.info("Draft method returned no QBs, falling back to dropback threshold")
            replacement = identify_replacement_qbs_by_dropbacks(
                cqb_data, max_dropbacks, min_dropbacks
            )
    else:
        replacement = identify_replacement_qbs_by_dropbacks(
            cqb_data, max_dropbacks, min_dropbacks
        )

    if len(replacement) == 0:
        logger.warning("No replacement-level QBs found — using default cQB of 85")
        return {
            "replacement_cqb": 85.0,
            "replacement_cqb_std": 0.0,
            "replacement_wpv_plus": 92.5,
            "n_replacement_seasons": 0,
            "per_season": {},
            "method": method,
        }

    # Per-season breakdown
    per_season = {}
    if "season" in replacement.columns:
        for season, group in replacement.groupby("season"):
            per_season[int(season)] = {
                "cqb": round(float(group["cqb"].mean()), 1),
                "n": len(group),
            }
            if "wpv_plus" in group.columns:
                per_season[int(season)]["wpv_plus"] = round(float(group["wpv_plus"].mean()), 1)

    # Overall replacement level
    if pool_across_seasons:
        replacement_cqb = float(replacement["cqb"].mean())
        replacement_cqb_std = float(replacement["cqb"].std()) if len(replacement) > 1 else 0.0
    else:
        # Use per-season means, then average those
        season_means = replacement.groupby("season")["cqb"].mean()
        replacement_cqb = float(season_means.mean())
        replacement_cqb_std = float(season_means.std()) if len(season_means) > 1 else 0.0

    # wPV+ replacement level
    replacement_wpv_plus = np.nan
    if "wpv_plus" in replacement.columns:
        replacement_wpv_plus = float(replacement["wpv_plus"].mean())

    # Sanity check
    if replacement_cqb < 75 or replacement_cqb > 92:
        logger.warning(
            f"Replacement cQB = {replacement_cqb:.1f} is outside expected 75–92 range. "
            f"Check identification criteria."
        )

    # Stability check
    if replacement_cqb_std > 5:
        logger.warning(
            f"Replacement cQB std = {replacement_cqb_std:.1f} > 5 across seasons. "
            f"Consider pooling across seasons for stability."
        )

    result = {
        "replacement_cqb": round(replacement_cqb, 1),
        "replacement_cqb_std": round(replacement_cqb_std, 1),
        "replacement_wpv_plus": round(replacement_wpv_plus, 1) if not np.isnan(replacement_wpv_plus) else None,
        "n_replacement_seasons": len(replacement),
        "per_season": per_season,
        "method": method,
    }

    logger.info(
        f"Replacement level: cQB={replacement_cqb:.1f} "
        f"(std={replacement_cqb_std:.1f}, n={len(replacement)})"
    )

    return result


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def save_replacement_level(result: dict) -> Path:
    """Save replacement level calibration to JSON.

    Args:
        result: Output from compute_replacement_level().

    Returns:
        Path to the saved JSON.
    """
    root = project_root()
    path = root / "output" / "metrics" / "replacement_level.json"
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w") as f:
        json.dump(result, f, indent=2)

    logger.info(f"Replacement level saved: {path}")
    return path
