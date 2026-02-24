"""Generate sorted CSV leaderboards to output/leaderboards/."""

from __future__ import annotations

import pandas as pd

from src.utils.config import project_root
from src.utils.io import write_csv


def export_passing_leaderboard(
    pass_lb: pd.DataFrame,
    season: int | None = None,
) -> None:
    """Export a passing wPV+ leaderboard to CSV.

    Args:
        pass_lb: Passing leaderboard DataFrame.
        season: Season label for the filename.
    """
    root = project_root()
    suffix = f"_{season}" if season else ""
    path = root / "output" / "leaderboards" / f"wpv_pass_leaderboard{suffix}.csv"

    cols = ["player_id", "player_name", "total_plays", "wpv_pass", "wpv_pass_plus"]
    if "season" in pass_lb.columns:
        cols = ["season"] + cols
    out = pass_lb[[c for c in cols if c in pass_lb.columns]].copy()
    out = out.sort_values("wpv_pass_plus", ascending=False).reset_index(drop=True)
    out.index = out.index + 1
    out.index.name = "rank"

    write_csv(out, path)
    print(f"Passing leaderboard exported → {path}")


def export_rushing_leaderboard(
    rush_lb: pd.DataFrame,
    season: int | None = None,
) -> None:
    """Export a rushing wPV+ leaderboard to CSV.

    Args:
        rush_lb: Rushing leaderboard DataFrame.
        season: Season label for the filename.
    """
    root = project_root()
    suffix = f"_{season}" if season else ""
    path = root / "output" / "leaderboards" / f"wpv_rush_leaderboard{suffix}.csv"

    cols = ["player_id", "player_name", "total_plays", "wpv_rush", "wpv_rush_plus"]
    if "season" in rush_lb.columns:
        cols = ["season"] + cols
    out = rush_lb[[c for c in cols if c in rush_lb.columns]].copy()
    out = out.sort_values("wpv_rush_plus", ascending=False).reset_index(drop=True)
    out.index = out.index + 1
    out.index.name = "rank"

    write_csv(out, path)
    print(f"Rushing leaderboard exported → {path}")


def print_top_n(
    lb: pd.DataFrame,
    metric_col: str,
    plus_col: str,
    label: str,
    n: int = 10,
) -> None:
    """Pretty-print the top N players from a leaderboard.

    Args:
        lb: Leaderboard DataFrame.
        metric_col: The rate stat column name.
        plus_col: The indexed (plus) column name.
        label: Label for the header.
        n: Number of players to show.
    """
    top = lb.head(n).copy()
    print(f"\n{'='*60}")
    print(f"  TOP {n} — {label}")
    print(f"{'='*60}")
    print(f"  {'Rank':<5} {'Player':<25} {'Plays':>6} {metric_col:>8} {plus_col:>8}")
    print(f"  {'-'*5} {'-'*25} {'-'*6} {'-'*8} {'-'*8}")
    for i, (_, row) in enumerate(top.iterrows(), 1):
        print(f"  {i:<5} {row['player_name']:<25} {int(row['total_plays']):>6} "
              f"{row[metric_col]:>8.3f} {row[plus_col]:>8.1f}")
    print(f"{'='*60}\n")
