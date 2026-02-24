"""Predictive regression — first-half metrics predicting second-half outcomes.

Answers: "Which metric, measured in the first half of a season, best predicts
actual performance in the second half?"

This is the single most important validation test.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

from src.utils.config import ValidationConfig, project_root
from src.utils.io import write_csv

logger = logging.getLogger(__name__)

PREDICTOR_METRICS = [
    "wpv_plus", "cqb", "cpoe_ours",
    "epa_per_play", "cpoe_nfl", "passer_rating", "any_a",
]

TARGET_OUTCOMES = [
    "yards_per_attempt",
    "td_rate",
    "int_rate",
    "any_a",
    "epa_per_play",
]


def build_predictive_pairs(val_data: pd.DataFrame) -> pd.DataFrame:
    """Pair first-half predictors with second-half targets.

    Returns DataFrame with *_h1 predictor columns and *_h2 target columns.
    """
    h1 = val_data[val_data["half"] == 1].copy()
    h2 = val_data[val_data["half"] == 2].copy()
    merged = h1.merge(h2, on=["player_id", "season"], suffixes=("_h1", "_h2"))
    return merged


def _fit_ols(x: np.ndarray, y: np.ndarray):
    """Fit simple OLS and return R², adj_R², RMSE, coef, p-value."""
    n = len(x)
    if n < 5:
        return np.nan, np.nan, np.nan, np.nan, np.nan

    X = x.reshape(-1, 1)
    model = LinearRegression().fit(X, y)
    y_pred = model.predict(X)

    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - 2) if n > 2 else r2
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    coef = model.coef_[0]

    # P-value for the coefficient via t-test
    if n > 2 and ss_tot > 0:
        se_coef = np.sqrt(ss_res / (n - 2) / np.sum((x - x.mean()) ** 2))
        t_stat = coef / se_coef if se_coef > 0 else 0
        p_val = 2 * stats.t.sf(abs(t_stat), df=n - 2)
    else:
        p_val = np.nan

    return r2, adj_r2, rmse, coef, p_val


def run_predictive(val_data: pd.DataFrame, val_cfg: ValidationConfig) -> pd.DataFrame:
    """Run predictive regression: first-half metric → second-half outcome.

    Args:
        val_data: Validation data with half=1 and half=2 rows.
        val_cfg: Validation config.

    Returns:
        Full results DataFrame (n_predictors × n_targets rows).
    """
    root = project_root()
    out_dir = root / val_cfg.output_dir
    plot_dir = out_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    paired = build_predictive_pairs(val_data)
    if len(paired) == 0:
        logger.warning("No paired data for predictive regression")
        return pd.DataFrame()

    results = []
    for predictor in PREDICTOR_METRICS:
        pred_col = f"{predictor}_h1"
        if pred_col not in paired.columns:
            continue

        for target in TARGET_OUTCOMES:
            tgt_col = f"{target}_h2"
            if tgt_col not in paired.columns:
                continue

            mask = paired[pred_col].notna() & paired[tgt_col].notna()
            x = paired.loc[mask, pred_col].values
            y = paired.loc[mask, tgt_col].values

            r2, adj_r2, rmse, coef, p_val = _fit_ols(x, y)
            results.append({
                "predictor": predictor,
                "target": target,
                "r_squared": round(r2, 4) if not np.isnan(r2) else np.nan,
                "adj_r_squared": round(adj_r2, 4) if not np.isnan(adj_r2) else np.nan,
                "rmse": round(rmse, 6) if not np.isnan(rmse) else np.nan,
                "coef": round(coef, 6) if not np.isnan(coef) else np.nan,
                "p_value": p_val,
                "n": int(mask.sum()),
            })

    results_df = pd.DataFrame(results)
    write_csv(results_df, out_dir / "predictive_results.csv")
    logger.info(f"Predictive results saved ({len(results_df)} rows)")

    # --- R² heatmap ---
    _plot_heatmap(results_df, val_cfg)

    # --- Grouped bar charts ---
    _plot_bars(results_df, val_cfg)

    return results_df


def _plot_heatmap(results_df: pd.DataFrame, val_cfg: ValidationConfig) -> None:
    """Generate R² heatmap: predictors (rows) × targets (cols)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    if len(results_df) == 0:
        return

    pcfg = val_cfg.plots
    sns.set_style(pcfg.style)

    pivot = results_df.pivot(index="predictor", columns="target", values="r_squared")

    # Reorder rows to put our metrics first
    our_order = [m for m in PREDICTOR_METRICS if m in pivot.index]
    pivot = pivot.reindex(our_order)

    fig, ax = plt.subplots(figsize=tuple(pcfg.single_figsize))
    sns.heatmap(
        pivot,
        annot=True,
        fmt=".3f",
        cmap="YlOrRd",
        vmin=0,
        vmax=max(0.3, pivot.max().max() * 1.1),
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Predictive R²: First-Half Metric → Second-Half Outcome", fontsize=13)
    ax.set_xlabel("Target (Second Half)")
    ax.set_ylabel("Predictor (First Half)")

    fig.tight_layout()
    root = project_root()
    path = root / val_cfg.output_dir / "plots" / "predictive_heatmap.png"
    fig.savefig(path, dpi=pcfg.dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Predictive heatmap saved → {path}")


def _plot_bars(results_df: pd.DataFrame, val_cfg: ValidationConfig) -> None:
    """Generate grouped bar chart of R² per target variable."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    if len(results_df) == 0:
        return

    pcfg = val_cfg.plots
    sns.set_style(pcfg.style)
    palette = sns.color_palette(pcfg.palette, n_colors=len(PREDICTOR_METRICS))

    targets = [t for t in TARGET_OUTCOMES if t in results_df["target"].unique()]
    n_targets = len(targets)
    if n_targets == 0:
        return

    ncols = min(3, n_targets)
    nrows = (n_targets + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=tuple(pcfg.multi_figsize))
    if nrows == 1 and ncols == 1:
        axes = np.array([axes])
    axes = np.atleast_2d(axes)

    for idx, target in enumerate(targets):
        row, col_idx = divmod(idx, ncols)
        ax = axes[row, col_idx]

        sub = results_df[results_df["target"] == target].copy()
        # Order predictors consistently
        sub = sub.set_index("predictor").reindex(PREDICTOR_METRICS).reset_index()
        sub = sub.dropna(subset=["r_squared"])

        colors = []
        for _, r in sub.iterrows():
            if r["predictor"] in ("wpv_plus", "cqb", "cpoe_ours"):
                colors.append(pcfg.our_color)
            else:
                colors.append(pcfg.comparison_color)

        ax.bar(range(len(sub)), sub["r_squared"], color=colors)
        ax.set_xticks(range(len(sub)))
        ax.set_xticklabels(sub["predictor"], rotation=45, ha="right", fontsize=8)
        ax.set_ylabel("R²")
        ax.set_title(f"Predicting: {target}", fontsize=10)
        ax.set_ylim(0, max(0.1, sub["r_squared"].max() * 1.3))

    for idx in range(n_targets, nrows * ncols):
        row, col_idx = divmod(idx, ncols)
        axes[row, col_idx].set_visible(False)

    fig.suptitle("Predictive R² by Target (1st Half → 2nd Half)", fontsize=14, y=1.02)
    fig.tight_layout()

    root = project_root()
    path = root / val_cfg.output_dir / "plots" / "predictive_bars.png"
    fig.savefig(path, dpi=pcfg.dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Predictive bar charts saved → {path}")
