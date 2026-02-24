"""Year-over-year persistence — correlate metric in year N with year N+1.

Answers: "Does this metric in year N predict the same metric in year N+1?
Is it measuring stable talent or single-season noise?"
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy import stats

from src.utils.config import ValidationConfig, project_root
from src.utils.io import write_csv

logger = logging.getLogger(__name__)

METRIC_COLS = [
    "wpv_plus", "cqb", "cpoe_ours",
    "epa_per_play", "cpoe_nfl", "passer_rating", "any_a",
]


def _pearson_with_ci(x: np.ndarray, y: np.ndarray, alpha: float = 0.05):
    """Compute Pearson r with p-value and CI via Fisher z-transformation."""
    n = len(x)
    if n < 4:
        return np.nan, np.nan, np.nan, np.nan
    r, p = stats.pearsonr(x, y)
    r_clamped = np.clip(r, -0.9999, 0.9999)
    z = np.arctanh(r_clamped)
    se = 1.0 / np.sqrt(n - 3)
    z_crit = stats.norm.ppf(1 - alpha / 2)
    ci_lo = np.tanh(z - z_crit * se)
    ci_hi = np.tanh(z + z_crit * se)
    return r, p, ci_lo, ci_hi


def build_consecutive_pairs(val_data: pd.DataFrame) -> pd.DataFrame:
    """Build paired DataFrame of consecutive season metrics per QB.

    Uses full-season data (half == 0) only.
    """
    full = val_data[val_data["half"] == 0].copy()
    seasons = sorted(full["season"].unique())

    pairs = []
    for i in range(len(seasons) - 1):
        s1, s2 = seasons[i], seasons[i + 1]
        d1 = full[full["season"] == s1]
        d2 = full[full["season"] == s2]
        merged = d1.merge(d2, on="player_id", suffixes=("_n", "_n1"))
        merged["transition"] = f"{s1}\u2192{s2}"
        pairs.append(merged)

    if not pairs:
        return pd.DataFrame()
    return pd.concat(pairs, ignore_index=True)


def run_year_over_year(val_data: pd.DataFrame, val_cfg: ValidationConfig) -> pd.DataFrame:
    """Run year-over-year persistence analysis.

    Args:
        val_data: Validation data with half=0 rows (full season).
        val_cfg: Validation config.

    Returns:
        Summary results DataFrame.
    """
    root = project_root()
    out_dir = root / val_cfg.output_dir
    plot_dir = out_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    paired = build_consecutive_pairs(val_data)
    if len(paired) == 0:
        logger.warning("No consecutive-season pairs for YoY analysis")
        return pd.DataFrame()

    # --- Overall correlations ---
    summary_rows = []
    for metric in METRIC_COLS:
        col_n = f"{metric}_n"
        col_n1 = f"{metric}_n1"
        if col_n not in paired.columns or col_n1 not in paired.columns:
            continue

        mask = paired[col_n].notna() & paired[col_n1].notna()
        x = paired.loc[mask, col_n].values
        y = paired.loc[mask, col_n1].values

        r, p, ci_lo, ci_hi = _pearson_with_ci(x, y)
        summary_rows.append({
            "metric": metric,
            "pearson_r": round(r, 4) if not np.isnan(r) else np.nan,
            "p_value": p,
            "n_observations": len(x),
            "95_ci_lower": round(ci_lo, 4) if not np.isnan(ci_lo) else np.nan,
            "95_ci_upper": round(ci_hi, 4) if not np.isnan(ci_hi) else np.nan,
        })

    summary_df = pd.DataFrame(summary_rows)
    write_csv(summary_df, out_dir / "yoy_results.csv")

    # --- Per-transition breakdown ---
    trans_rows = []
    for trans in sorted(paired["transition"].unique()):
        tp = paired[paired["transition"] == trans]
        for metric in METRIC_COLS:
            col_n = f"{metric}_n"
            col_n1 = f"{metric}_n1"
            if col_n not in tp.columns or col_n1 not in tp.columns:
                continue
            mask = tp[col_n].notna() & tp[col_n1].notna()
            x = tp.loc[mask, col_n].values
            y = tp.loc[mask, col_n1].values
            if len(x) < 4:
                continue
            r, _ = stats.pearsonr(x, y)
            trans_rows.append({
                "transition": trans,
                "metric": metric,
                "pearson_r": round(r, 4),
                "n_observations": len(x),
            })

    trans_df = pd.DataFrame(trans_rows)
    write_csv(trans_df, out_dir / "yoy_by_transition.csv")

    # --- Scatter plot ---
    _plot_yoy_scatter(paired, val_cfg, summary_df)

    return summary_df


def _plot_yoy_scatter(
    paired: pd.DataFrame,
    val_cfg: ValidationConfig,
    summary_df: pd.DataFrame,
) -> None:
    """Generate scatter plot matrix: year N vs year N+1 per metric."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    pcfg = val_cfg.plots
    sns.set_style(pcfg.style)

    available = [m for m in METRIC_COLS
                 if f"{m}_n" in paired.columns and f"{m}_n1" in paired.columns]
    n_metrics = len(available)
    if n_metrics == 0:
        return

    ncols = min(4, n_metrics)
    nrows = (n_metrics + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=tuple(pcfg.multi_figsize))
    if nrows == 1 and ncols == 1:
        axes = np.array([axes])
    axes = np.atleast_2d(axes)

    thresholds = {
        "wpv_plus": val_cfg.yoy.wpv_plus,
        "cqb": val_cfg.yoy.cqb,
    }

    for idx, metric in enumerate(available):
        row, col = divmod(idx, ncols)
        ax = axes[row, col]
        col_n = f"{metric}_n"
        col_n1 = f"{metric}_n1"

        mask = paired[col_n].notna() & paired[col_n1].notna()
        x = paired.loc[mask, col_n].values
        y = paired.loc[mask, col_n1].values

        is_ours = metric in ("wpv_plus", "cqb", "cpoe_ours")
        color = pcfg.our_color if is_ours else pcfg.comparison_color

        r_row = summary_df[summary_df["metric"] == metric]
        r_val = r_row["pearson_r"].values[0] if len(r_row) > 0 else np.nan
        thresh = thresholds.get(metric)
        if thresh and not np.isnan(r_val) and r_val < thresh:
            color = pcfg.fail_color

        ax.scatter(x, y, alpha=0.4, s=20, color=color, edgecolors="none")

        if len(x) >= 2:
            m_slope, b_int = np.polyfit(x, y, 1)
            x_range = np.linspace(x.min(), x.max(), 100)
            ax.plot(x_range, m_slope * x_range + b_int, color=color, lw=1.5)

        ax.set_xlabel(f"{metric} (Year N)")
        ax.set_ylabel(f"{metric} (Year N+1)")
        r_str = f"r={r_val:.3f}" if not np.isnan(r_val) else "r=N/A"
        ax.set_title(f"{metric}\n{r_str}  n={len(x)}", fontsize=10)

    for idx in range(n_metrics, nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row, col].set_visible(False)

    fig.suptitle("Year-over-Year Persistence: Year N vs Year N+1", fontsize=14, y=1.02)
    fig.tight_layout()

    root = project_root()
    path = root / val_cfg.output_dir / "plots" / "yoy_scatter.png"
    fig.savefig(path, dpi=pcfg.dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"YoY scatter plot saved → {path}")
