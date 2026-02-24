"""Split-half stability — correlate first-half vs second-half metric values.

Answers: "Is this metric measuring something real and persistent within a
single season, or is it mostly noise?"
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.utils.config import ValidationConfig, project_root
from src.utils.io import write_csv

logger = logging.getLogger(__name__)

# Metrics to evaluate
METRIC_COLS = [
    "wpv_plus", "cqb", "cpoe_ours",
    "epa_per_play", "cpoe_nfl", "passer_rating", "any_a",
]


def _pearson_with_ci(x: np.ndarray, y: np.ndarray, alpha: float = 0.05):
    """Compute Pearson r with p-value and confidence interval (Fisher z)."""
    n = len(x)
    if n < 4:
        return np.nan, np.nan, np.nan, np.nan
    r, p = stats.pearsonr(x, y)
    # Fisher z-transformation for CI
    r_clamped = np.clip(r, -0.9999, 0.9999)
    z = np.arctanh(r_clamped)
    se = 1.0 / np.sqrt(n - 3)
    z_crit = stats.norm.ppf(1 - alpha / 2)
    ci_lo = np.tanh(z - z_crit * se)
    ci_hi = np.tanh(z + z_crit * se)
    return r, p, ci_lo, ci_hi


def build_paired_halves(val_data: pd.DataFrame) -> pd.DataFrame:
    """Build a DataFrame pairing first-half and second-half metrics per QB-season.

    Returns DataFrame with columns:
        player_id, season, metric_first_half, metric_second_half (for each metric)
    """
    h1 = val_data[val_data["half"] == 1].copy()
    h2 = val_data[val_data["half"] == 2].copy()

    # Suffix columns for merge
    merged = h1.merge(
        h2,
        on=["player_id", "season"],
        suffixes=("_h1", "_h2"),
    )
    return merged


def run_split_half(val_data: pd.DataFrame, val_cfg: ValidationConfig) -> pd.DataFrame:
    """Run split-half stability analysis.

    Args:
        val_data: Validation data with half=1 and half=2 rows.
        val_cfg: Validation config with thresholds and output paths.

    Returns:
        Summary results DataFrame.
    """
    root = project_root()
    out_dir = root / val_cfg.output_dir
    plot_dir = out_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    paired = build_paired_halves(val_data)
    if len(paired) == 0:
        logger.warning("No paired half-season data available for split-half")
        return pd.DataFrame()

    # --- Overall correlations ---
    summary_rows = []
    for metric in METRIC_COLS:
        col_h1 = f"{metric}_h1"
        col_h2 = f"{metric}_h2"
        if col_h1 not in paired.columns or col_h2 not in paired.columns:
            continue

        mask = paired[col_h1].notna() & paired[col_h2].notna()
        x = paired.loc[mask, col_h1].values
        y = paired.loc[mask, col_h2].values
        n = len(x)

        r, p, ci_lo, ci_hi = _pearson_with_ci(x, y)

        summary_rows.append({
            "metric": metric,
            "pearson_r": round(r, 4) if not np.isnan(r) else np.nan,
            "p_value": p,
            "n_observations": n,
            "95_ci_lower": round(ci_lo, 4) if not np.isnan(ci_lo) else np.nan,
            "95_ci_upper": round(ci_hi, 4) if not np.isnan(ci_hi) else np.nan,
        })

    summary_df = pd.DataFrame(summary_rows)
    write_csv(summary_df, out_dir / "split_half_results.csv")
    logger.info(f"Split-half summary saved ({len(summary_df)} metrics)")

    # --- Per-season breakdown ---
    season_rows = []
    for season in sorted(paired["season"].unique()):
        sp = paired[paired["season"] == season]
        for metric in METRIC_COLS:
            col_h1 = f"{metric}_h1"
            col_h2 = f"{metric}_h2"
            if col_h1 not in sp.columns or col_h2 not in sp.columns:
                continue
            mask = sp[col_h1].notna() & sp[col_h2].notna()
            x = sp.loc[mask, col_h1].values
            y = sp.loc[mask, col_h2].values
            n = len(x)
            if n < 4:
                continue
            r, _ = stats.pearsonr(x, y)
            season_rows.append({
                "season": season,
                "metric": metric,
                "pearson_r": round(r, 4),
                "n_observations": n,
            })

    season_df = pd.DataFrame(season_rows)
    write_csv(season_df, out_dir / "split_half_by_season.csv")

    # --- Scatter plot matrix ---
    _plot_split_half_scatter(paired, val_cfg, summary_df)

    return summary_df


def _plot_split_half_scatter(
    paired: pd.DataFrame,
    val_cfg: ValidationConfig,
    summary_df: pd.DataFrame,
) -> None:
    """Generate scatter plot matrix: first-half vs second-half per metric."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    pcfg = val_cfg.plots
    sns.set_style(pcfg.style)

    available = [m for m in METRIC_COLS
                 if f"{m}_h1" in paired.columns and f"{m}_h2" in paired.columns]
    n_metrics = len(available)
    if n_metrics == 0:
        return

    ncols = min(4, n_metrics)
    nrows = (n_metrics + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=tuple(pcfg.multi_figsize))
    if nrows == 1 and ncols == 1:
        axes = np.array([axes])
    axes = np.atleast_2d(axes)

    # Thresholds lookup
    thresholds = {
        "wpv_plus": val_cfg.split_half.wpv_plus,
        "cqb": val_cfg.split_half.cqb,
        "cpoe_ours": val_cfg.split_half.cpoe_ours,
    }

    for idx, metric in enumerate(available):
        row, col = divmod(idx, ncols)
        ax = axes[row, col]
        col_h1 = f"{metric}_h1"
        col_h2 = f"{metric}_h2"

        mask = paired[col_h1].notna() & paired[col_h2].notna()
        x = paired.loc[mask, col_h1].values
        y = paired.loc[mask, col_h2].values

        is_ours = metric in ("wpv_plus", "cqb", "cpoe_ours")
        color = pcfg.our_color if is_ours else pcfg.comparison_color

        # Check pass/fail
        r_row = summary_df[summary_df["metric"] == metric]
        r_val = r_row["pearson_r"].values[0] if len(r_row) > 0 else np.nan
        thresh = thresholds.get(metric)
        if thresh and not np.isnan(r_val) and r_val < thresh:
            color = pcfg.fail_color

        ax.scatter(x, y, alpha=0.4, s=20, color=color, edgecolors="none")

        # Regression line
        if len(x) >= 2:
            m_slope, b_int = np.polyfit(x, y, 1)
            x_range = np.linspace(x.min(), x.max(), 100)
            ax.plot(x_range, m_slope * x_range + b_int, color=color, lw=1.5)

        ax.set_xlabel(f"{metric} (1st half)")
        ax.set_ylabel(f"{metric} (2nd half)")
        r_str = f"r={r_val:.3f}" if not np.isnan(r_val) else "r=N/A"
        n_str = f"n={len(x)}"
        ax.set_title(f"{metric}\n{r_str}  {n_str}", fontsize=10)

    # Hide unused axes
    for idx in range(n_metrics, nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row, col].set_visible(False)

    fig.suptitle("Split-Half Stability: 1st Half vs 2nd Half", fontsize=14, y=1.02)
    fig.tight_layout()

    root = project_root()
    path = root / val_cfg.output_dir / "plots" / "split_half_scatter.png"
    fig.savefig(path, dpi=pcfg.dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Split-half scatter plot saved → {path}")
