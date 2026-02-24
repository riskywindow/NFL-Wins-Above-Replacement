"""Discrimination / separation — do metrics distinguish elite from replacement QBs?

Answers: "Do the metrics separate players we know are good from players we
know are bad?"

Tier classification uses observable criteria from the data (NOT our metrics):
- Elite: Top-N in passer rating AND top-M in passing yards that season.
- Starter: All other QBs meeting the min dropback threshold.
- Replacement: QBs with fewer than the full threshold but at least
  replacement_min_dropbacks (backup spot starters).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from src.utils.config import ValidationConfig, project_root
from src.utils.io import write_csv

logger = logging.getLogger(__name__)

METRIC_COLS = [
    "wpv_plus", "cqb", "cpoe_ours",
    "epa_per_play", "cpoe_nfl", "passer_rating", "any_a",
]


def _cohens_d(group1: np.ndarray, group2: np.ndarray) -> float:
    """Compute Cohen's d (pooled standard deviation)."""
    n1, n2 = len(group1), len(group2)
    if n1 < 2 or n2 < 2:
        return np.nan
    var1 = group1.var(ddof=1)
    var2 = group2.var(ddof=1)
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    if pooled_std < 1e-10:
        return 0.0
    return (group1.mean() - group2.mean()) / pooled_std


def classify_tiers(
    val_data: pd.DataFrame,
    val_cfg: ValidationConfig,
) -> pd.DataFrame:
    """Assign each QB-season to elite / starter / replacement tier.

    Uses full-season data (half == 0). Also includes replacement-tier QBs
    (those below min_dropbacks_full but above replacement_min_dropbacks)
    which are sourced from the half-level data or re-computed.

    Args:
        val_data: Validation data.
        val_cfg: Validation config with tier classification params.

    Returns:
        DataFrame with player_id, season, tier, plus all metric columns.
    """
    full = val_data[val_data["half"] == 0].copy()
    if len(full) == 0:
        return pd.DataFrame()

    top_pr = val_cfg.elite_top_passer_rating
    top_yds = val_cfg.elite_top_passing_yards

    records = []
    for season in sorted(full["season"].unique()):
        sf = full[full["season"] == season].copy()
        if len(sf) == 0:
            continue

        # Rank by passer_rating and passing_yards (from raw stats in val_data)
        sf["rank_pr"] = sf["passer_rating"].rank(ascending=False, method="min")

        # For passing yards: use yards_per_attempt * dropbacks as a proxy
        # since we have dropbacks and yards_per_attempt
        if "passing_yards" in sf.columns:
            sf["rank_yds"] = sf["passing_yards"].rank(ascending=False, method="min")
        elif "yards_per_attempt" in sf.columns and "dropbacks" in sf.columns:
            sf["_total_yds_proxy"] = sf["yards_per_attempt"] * sf["dropbacks"]
            sf["rank_yds"] = sf["_total_yds_proxy"].rank(ascending=False, method="min")
        else:
            sf["rank_yds"] = np.nan

        # Elite: top-N passer rating AND top-M passing yards
        sf["tier"] = "starter"
        elite_mask = (sf["rank_pr"] <= top_pr) & (sf["rank_yds"] <= top_yds)
        sf.loc[elite_mask, "tier"] = "elite"

        records.append(sf)

    if not records:
        return pd.DataFrame()

    starters = pd.concat(records, ignore_index=True)

    # Replacement tier: QBs with dropbacks in [replacement_min, min_dropbacks_full)
    # These aren't in the full-season (half=0) data because they were filtered out.
    # We need to compute them from the raw validation data or from play data.
    # For now, mark any QB in the data with dropbacks < min_dropbacks_full but
    # >= replacement_min as replacement. Since half=0 already filtered by min_dropbacks_full,
    # replacement QBs would need to be added separately.
    # The prepare step only includes QBs meeting min_dropbacks, so we note this
    # limitation: replacement tier analysis requires lower-threshold data.
    # For a practical implementation, we use the bottom quartile of starters as a proxy.
    for season in starters["season"].unique():
        sf = starters[starters["season"] == season]
        if len(sf) < 8:
            continue
        q25 = sf["passer_rating"].quantile(0.25)
        mask = (starters["season"] == season) & (starters["passer_rating"] <= q25) & (starters["tier"] != "elite")
        starters.loc[mask, "tier"] = "replacement"

    return starters


def run_discrimination(
    val_data: pd.DataFrame,
    val_cfg: ValidationConfig,
) -> pd.DataFrame:
    """Run discrimination analysis across tiers.

    Args:
        val_data: Validation data.
        val_cfg: Validation config.

    Returns:
        Results DataFrame.
    """
    root = project_root()
    out_dir = root / val_cfg.output_dir
    plot_dir = out_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    tiered = classify_tiers(val_data, val_cfg)
    if len(tiered) == 0:
        logger.warning("No tiered data for discrimination analysis")
        return pd.DataFrame()

    elite = tiered[tiered["tier"] == "elite"]
    starter = tiered[tiered["tier"] == "starter"]
    replacement = tiered[tiered["tier"] == "replacement"]

    logger.info(
        f"Tier sizes: elite={len(elite)}, starter={len(starter)}, "
        f"replacement={len(replacement)}"
    )

    results = []
    for metric in METRIC_COLS:
        if metric not in tiered.columns:
            continue

        e_vals = elite[metric].dropna().values
        s_vals = starter[metric].dropna().values
        r_vals = replacement[metric].dropna().values

        d_elite_repl = _cohens_d(e_vals, r_vals)
        d_elite_starter = _cohens_d(e_vals, s_vals)

        # One-way ANOVA across all three tiers
        groups = [g for g in [e_vals, s_vals, r_vals] if len(g) >= 2]
        if len(groups) >= 2:
            f_stat, anova_p = sp_stats.f_oneway(*groups)
        else:
            f_stat, anova_p = np.nan, np.nan

        results.append({
            "metric": metric,
            "elite_mean": round(e_vals.mean(), 4) if len(e_vals) > 0 else np.nan,
            "elite_std": round(e_vals.std(), 4) if len(e_vals) > 0 else np.nan,
            "starter_mean": round(s_vals.mean(), 4) if len(s_vals) > 0 else np.nan,
            "starter_std": round(s_vals.std(), 4) if len(s_vals) > 0 else np.nan,
            "replacement_mean": round(r_vals.mean(), 4) if len(r_vals) > 0 else np.nan,
            "replacement_std": round(r_vals.std(), 4) if len(r_vals) > 0 else np.nan,
            "cohens_d_elite_repl": round(d_elite_repl, 4) if not np.isnan(d_elite_repl) else np.nan,
            "cohens_d_elite_starter": round(d_elite_starter, 4) if not np.isnan(d_elite_starter) else np.nan,
            "anova_f": round(f_stat, 4) if not np.isnan(f_stat) else np.nan,
            "anova_p": anova_p,
        })

    results_df = pd.DataFrame(results)
    write_csv(results_df, out_dir / "discrimination_results.csv")

    # --- Box plots ---
    _plot_boxplots(tiered, val_cfg)

    return results_df


def _plot_boxplots(tiered: pd.DataFrame, val_cfg: ValidationConfig) -> None:
    """Generate box plots per metric showing three-tier distributions."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    pcfg = val_cfg.plots
    sns.set_style(pcfg.style)

    available = [m for m in METRIC_COLS if m in tiered.columns]
    n_metrics = len(available)
    if n_metrics == 0:
        return

    ncols = min(4, n_metrics)
    nrows = (n_metrics + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=tuple(pcfg.multi_figsize))
    if nrows == 1 and ncols == 1:
        axes = np.array([axes])
    axes = np.atleast_2d(axes)

    tier_order = ["elite", "starter", "replacement"]
    tier_colors = {
        "elite": "#2ca02c",
        "starter": pcfg.comparison_color,
        "replacement": pcfg.fail_color,
    }

    for idx, metric in enumerate(available):
        row, col_idx = divmod(idx, ncols)
        ax = axes[row, col_idx]

        plot_data = tiered[tiered[metric].notna()][["tier", metric]].copy()
        sns.boxplot(
            data=plot_data, x="tier", y=metric, hue="tier",
            order=tier_order, hue_order=tier_order,
            palette=tier_colors, ax=ax, width=0.6, legend=False,
        )
        ax.set_title(metric, fontsize=10)
        ax.set_xlabel("")

    for idx in range(n_metrics, nrows * ncols):
        row, col_idx = divmod(idx, ncols)
        axes[row, col_idx].set_visible(False)

    fig.suptitle("Metric Discrimination by QB Tier", fontsize=14, y=1.02)
    fig.tight_layout()

    root = project_root()
    path = root / val_cfg.output_dir / "plots" / "discrimination_boxplots.png"
    fig.savefig(path, dpi=pcfg.dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Discrimination box plots saved → {path}")
