"""Face validity leaderboards — per-season comparison rankings + rank correlations.

Answers: "Do the rankings pass the smell test across multiple seasons?"
"""

from __future__ import annotations

import logging
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from src.utils.config import ValidationConfig, project_root
from src.utils.io import write_csv

logger = logging.getLogger(__name__)

RANK_METRICS = ["wpv_plus", "cqb", "epa_per_play", "passer_rating", "any_a"]


def run_leaderboards(val_data: pd.DataFrame, val_cfg: ValidationConfig) -> pd.DataFrame:
    """Generate per-season comparison leaderboards and rank correlations.

    Args:
        val_data: Validation data (uses half == 0 for full-season).
        val_cfg: Validation config.

    Returns:
        Rank correlation summary DataFrame.
    """
    root = project_root()
    out_dir = root / val_cfg.output_dir
    lb_dir = out_dir / "leaderboards"
    lb_dir.mkdir(parents=True, exist_ok=True)

    full = val_data[val_data["half"] == 0].copy()
    if len(full) == 0:
        logger.warning("No full-season data for leaderboards")
        return pd.DataFrame()

    available_metrics = [m for m in RANK_METRICS if m in full.columns]
    rank_corr_rows = []

    for season in sorted(full["season"].unique()):
        sf = full[full["season"] == season].copy()
        if len(sf) < 5:
            continue

        # Compute ranks for each metric (1 = best)
        for metric in available_metrics:
            col_name = f"rank_{metric.replace('_per_play', '').replace('_', '')}"
            sf[col_name] = sf[metric].rank(ascending=False, method="min").astype("Int64")

        # Build leaderboard columns
        lb_cols = []
        for m in available_metrics:
            rank_col = f"rank_{m.replace('_per_play', '').replace('_', '')}"
            lb_cols.extend([rank_col])
        lb_cols.extend(["player_name"])
        lb_cols.extend(available_metrics)
        lb_cols.append("dropbacks")
        lb_cols = [c for c in lb_cols if c in sf.columns]

        lb = sf[lb_cols].sort_values(
            f"rank_{available_metrics[0].replace('_per_play', '').replace('_', '')}",
        ).reset_index(drop=True)
        lb.index = lb.index + 1
        lb.index.name = "overall_rank"

        write_csv(lb, lb_dir / f"{season}_comparison.csv")

        # Compute Spearman rank correlations between all metric pairs
        for m1, m2 in combinations(available_metrics, 2):
            mask = sf[m1].notna() & sf[m2].notna()
            if mask.sum() < 5:
                continue
            rho, p = stats.spearmanr(sf.loc[mask, m1], sf.loc[mask, m2])
            rank_corr_rows.append({
                "season": season,
                "metric_1": m1,
                "metric_2": m2,
                "spearman_rho": round(rho, 4),
                "p_value": p,
                "n": int(mask.sum()),
            })

    rank_corr_df = pd.DataFrame(rank_corr_rows)
    write_csv(rank_corr_df, out_dir / "rank_correlations.csv")
    logger.info(
        f"Leaderboards saved for {len(full['season'].unique())} seasons, "
        f"rank correlations: {len(rank_corr_df)} pairs"
    )

    return rank_corr_df
