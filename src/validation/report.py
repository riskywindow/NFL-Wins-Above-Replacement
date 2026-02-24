"""Validation report generator — aggregates all results into a markdown report.

Produces output/validation/VALIDATION_REPORT.md with template-driven
interpretations filled from computed values.
"""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path

import pandas as pd

from src.utils.config import ValidationConfig, project_root
from src.utils.io import read_csv

logger = logging.getLogger(__name__)


def _df_to_md_table(df: pd.DataFrame, float_fmt: str = ".4f") -> str:
    """Convert a DataFrame to a markdown table string."""
    if len(df) == 0:
        return "*No data available.*\n"

    cols = df.columns.tolist()
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = []
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            val = row[c]
            if isinstance(val, float):
                cells.append(f"{val:{float_fmt}}")
            else:
                cells.append(str(val))
        rows.append("| " + " | ".join(cells) + " |")

    return "\n".join([header, sep] + rows) + "\n"


def _pass_fail(value: float, threshold: float) -> str:
    """Return PASS/FAIL based on threshold comparison."""
    if pd.isna(value):
        return "N/A"
    return "PASS" if value >= threshold else "FAIL"


def generate_report(val_cfg: ValidationConfig) -> str:
    """Generate the full validation markdown report.

    Reads all CSV result files from the validation output directory
    and compiles them into a single report.

    Returns:
        The report text (also saved to VALIDATION_REPORT.md).
    """
    root = project_root()
    out_dir = root / val_cfg.output_dir

    # Load result CSVs
    def _try_read(name: str) -> pd.DataFrame:
        path = out_dir / name
        if path.exists():
            return read_csv(path)
        return pd.DataFrame()

    sh_results = _try_read("split_half_results.csv")
    sh_by_season = _try_read("split_half_by_season.csv")
    yoy_results = _try_read("yoy_results.csv")
    yoy_by_trans = _try_read("yoy_by_transition.csv")
    pred_results = _try_read("predictive_results.csv")
    disc_results = _try_read("discrimination_results.csv")
    rank_corr = _try_read("rank_correlations.csv")

    # Helper to get metric r value
    def _get_r(df: pd.DataFrame, metric: str) -> float:
        row = df[df["metric"] == metric]
        if len(row) > 0 and "pearson_r" in row.columns:
            return row["pearson_r"].values[0]
        return float("nan")

    # Build report sections
    lines = []
    lines.append(f"# Gridiron Metrics — Validation Report")
    lines.append(f"Generated: {date.today().isoformat()}")
    lines.append(f"Seasons: {val_cfg.seasons[0]}–{val_cfg.seasons[-1]}")
    lines.append("")

    # --- Executive Summary ---
    lines.append("## Executive Summary")
    lines.append("")

    sh_wpv = _get_r(sh_results, "wpv_plus")
    sh_cqb = _get_r(sh_results, "cqb")
    sh_epa = _get_r(sh_results, "epa_per_play")
    yoy_wpv = _get_r(yoy_results, "wpv_plus")
    yoy_cqb = _get_r(yoy_results, "cqb")
    yoy_epa = _get_r(yoy_results, "epa_per_play")

    wpv_sh_pf = _pass_fail(sh_wpv, val_cfg.split_half.wpv_plus)
    cqb_sh_pf = _pass_fail(sh_cqb, val_cfg.split_half.cqb)
    wpv_yoy_pf = _pass_fail(yoy_wpv, val_cfg.yoy.wpv_plus)
    cqb_yoy_pf = _pass_fail(yoy_cqb, val_cfg.yoy.cqb)

    passes = sum(1 for pf in [wpv_sh_pf, cqb_sh_pf, wpv_yoy_pf, cqb_yoy_pf] if pf == "PASS")
    total = 4

    lines.append(
        f"wPV+ achieved a split-half r of {sh_wpv:.3f}, which "
        f"{'exceeds' if sh_wpv >= val_cfg.split_half.wpv_plus else 'falls below'} "
        f"the target threshold of {val_cfg.split_half.wpv_plus:.2f}. "
        f"cQB achieved a split-half r of {sh_cqb:.3f}, which "
        f"{'exceeds' if sh_cqb >= val_cfg.split_half.cqb else 'falls below'} "
        f"the target threshold of {val_cfg.split_half.cqb:.2f}. "
        f"For comparison, EPA/play achieved r = {sh_epa:.3f}."
    )
    lines.append("")
    lines.append(
        f"Year-over-year: wPV+ r = {yoy_wpv:.3f} ({wpv_yoy_pf}), "
        f"cQB r = {yoy_cqb:.3f} ({cqb_yoy_pf}), "
        f"EPA/play r = {yoy_epa:.3f}."
    )
    lines.append("")
    lines.append(f"**Overall: {passes}/{total} threshold tests passed.**")
    lines.append("")

    # --- Split-Half ---
    lines.append("## 1. Split-Half Stability")
    lines.append("")
    if len(sh_results) > 0:
        lines.append(_df_to_md_table(sh_results))
        lines.append("")
        best_metric = sh_results.loc[sh_results["pearson_r"].idxmax(), "metric"]
        best_r = sh_results["pearson_r"].max()
        lines.append(
            f"Most stable metric: **{best_metric}** (r = {best_r:.3f}). "
            f"EPA/play baseline: r = {sh_epa:.3f}."
        )
    else:
        lines.append("*No split-half results available.*")
    lines.append("")

    if len(sh_by_season) > 0:
        lines.append("### Per-Season Breakdown")
        lines.append("")
        lines.append(_df_to_md_table(sh_by_season))
    lines.append("")

    # --- YoY ---
    lines.append("## 2. Year-over-Year Persistence")
    lines.append("")
    if len(yoy_results) > 0:
        lines.append(_df_to_md_table(yoy_results))
        lines.append("")
        best_metric = yoy_results.loc[yoy_results["pearson_r"].idxmax(), "metric"]
        best_r = yoy_results["pearson_r"].max()
        lines.append(
            f"Most persistent metric: **{best_metric}** (r = {best_r:.3f}). "
            f"EPA/play: r = {yoy_epa:.3f}."
        )
    else:
        lines.append("*No year-over-year results available.*")
    lines.append("")

    if len(yoy_by_trans) > 0:
        lines.append("### Per-Transition Breakdown")
        lines.append("")
        lines.append(_df_to_md_table(yoy_by_trans))
    lines.append("")

    # --- Predictive ---
    lines.append("## 3. Predictive Power")
    lines.append("")
    if len(pred_results) > 0:
        lines.append("![Predictive Heatmap](plots/predictive_heatmap.png)")
        lines.append("")

        # Best predictor for each target
        lines.append("### Best Predictor per Target")
        lines.append("")
        for target in pred_results["target"].unique():
            sub = pred_results[pred_results["target"] == target]
            if len(sub) == 0:
                continue
            best_row = sub.loc[sub["r_squared"].idxmax()]
            lines.append(
                f"- **{target}**: {best_row['predictor']} "
                f"(R² = {best_row['r_squared']:.4f})"
            )
        lines.append("")

        # Check if cQB beats EPA for any_a target
        cqb_anya = pred_results[
            (pred_results["predictor"] == "cqb") & (pred_results["target"] == "any_a")
        ]
        epa_anya = pred_results[
            (pred_results["predictor"] == "epa_per_play") & (pred_results["target"] == "any_a")
        ]
        if len(cqb_anya) > 0 and len(epa_anya) > 0:
            cqb_r2 = cqb_anya["r_squared"].values[0]
            epa_r2 = epa_anya["r_squared"].values[0]
            if cqb_r2 > epa_r2:
                lines.append(
                    f"cQB outperforms EPA/play for predicting ANY/A "
                    f"(R² {cqb_r2:.4f} vs {epa_r2:.4f})."
                )
            else:
                lines.append(
                    f"EPA/play outperforms cQB for predicting ANY/A "
                    f"(R² {epa_r2:.4f} vs {cqb_r2:.4f})."
                )
        lines.append("")

        lines.append("### Full Results")
        lines.append("")
        lines.append(_df_to_md_table(pred_results))
    else:
        lines.append("*No predictive results available.*")
    lines.append("")

    # --- Discrimination ---
    lines.append("## 4. Discrimination")
    lines.append("")
    if len(disc_results) > 0:
        lines.append("![Discrimination Box Plots](plots/discrimination_boxplots.png)")
        lines.append("")
        lines.append(_df_to_md_table(disc_results))
        lines.append("")

        for _, row in disc_results.iterrows():
            d_er = row.get("cohens_d_elite_repl", float("nan"))
            target_er = val_cfg.discrimination_thresholds.cohens_d_elite_repl
            pf = _pass_fail(d_er, target_er)
            lines.append(
                f"- **{row['metric']}**: Cohen's d (elite vs replacement) = "
                f"{d_er:.2f} ({pf}, target > {target_er:.1f})"
            )
    else:
        lines.append("*No discrimination results available.*")
    lines.append("")

    # --- Rank Correlations ---
    lines.append("## 5. Rank Correlations")
    lines.append("")
    if len(rank_corr) > 0:
        # Summarize across seasons
        summary = rank_corr.groupby(["metric_1", "metric_2"]).agg(
            mean_rho=("spearman_rho", "mean"),
            n_seasons=("season", "nunique"),
        ).reset_index()
        summary["mean_rho"] = summary["mean_rho"].round(3)
        lines.append(_df_to_md_table(summary, float_fmt=".3f"))
        lines.append("")
        lines.append(
            "Moderate correlation (rho ~0.6–0.8) with existing metrics indicates "
            "our metrics capture similar-but-not-identical information."
        )
    else:
        lines.append("*No rank correlation data available.*")
    lines.append("")

    # --- Conclusion ---
    lines.append("## 6. Conclusion")
    lines.append("")
    lines.append("### Pass/Fail Assessment")
    lines.append("")
    lines.append(f"| Test | Metric | Value | Threshold | Result |")
    lines.append(f"| --- | --- | --- | --- | --- |")
    lines.append(f"| Split-Half | wPV+ | {sh_wpv:.3f} | > {val_cfg.split_half.wpv_plus} | {wpv_sh_pf} |")
    lines.append(f"| Split-Half | cQB | {sh_cqb:.3f} | > {val_cfg.split_half.cqb} | {cqb_sh_pf} |")
    lines.append(f"| YoY | wPV+ | {yoy_wpv:.3f} | > {val_cfg.yoy.wpv_plus} | {wpv_yoy_pf} |")
    lines.append(f"| YoY | cQB | {yoy_cqb:.3f} | > {val_cfg.yoy.cqb} | {cqb_yoy_pf} |")
    lines.append("")

    if passes == total:
        overall = "PASS"
        rec = "All thresholds met. Proceed to Phase 4 (Tier 3: Opponent Adjustment & WINS)."
    elif passes >= total // 2:
        overall = "NEEDS WORK"
        rec = (
            "Some thresholds missed. Review bucket definitions and cQB component weights "
            "before proceeding to Tier 3."
        )
    else:
        overall = "FAIL"
        rec = (
            "Most thresholds missed. Significant iteration needed on metric design "
            "before Tier 3 is justified."
        )

    lines.append(f"**Overall: {overall}**")
    lines.append("")
    lines.append(f"**Recommendation:** {rec}")
    lines.append("")

    report = "\n".join(lines)

    # Save
    report_path = out_dir / "VALIDATION_REPORT.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    logger.info(f"Validation report saved → {report_path}")

    return report


def print_console_summary(val_cfg: ValidationConfig) -> None:
    """Print a condensed validation summary to the console."""
    root = project_root()
    out_dir = root / val_cfg.output_dir

    def _try_read(name: str) -> pd.DataFrame:
        path = out_dir / name
        if path.exists():
            return read_csv(path)
        return pd.DataFrame()

    sh = _try_read("split_half_results.csv")
    yoy = _try_read("yoy_results.csv")
    pred = _try_read("predictive_results.csv")

    def _get(df, metric):
        row = df[df["metric"] == metric] if len(df) > 0 else pd.DataFrame()
        if len(row) > 0 and "pearson_r" in row.columns:
            return row["pearson_r"].values[0]
        return float("nan")

    def _sym(val, thresh):
        if pd.isna(val):
            return "?"
        return "\u2713" if val >= thresh else "\u2717"

    sh_wpv = _get(sh, "wpv_plus")
    sh_cqb = _get(sh, "cqb")
    sh_epa = _get(sh, "epa_per_play")
    yoy_wpv = _get(yoy, "wpv_plus")
    yoy_cqb = _get(yoy, "cqb")
    yoy_epa = _get(yoy, "epa_per_play")

    # Predictive R² for ANY/A target
    def _get_r2(df, predictor, target="any_a"):
        if len(df) == 0:
            return float("nan")
        row = df[(df["predictor"] == predictor) & (df["target"] == target)]
        if len(row) > 0:
            return row["r_squared"].values[0]
        return float("nan")

    pred_wpv = _get_r2(pred, "wpv_plus")
    pred_cqb = _get_r2(pred, "cqb")
    pred_epa = _get_r2(pred, "epa_per_play")

    passes = sum([
        sh_wpv >= val_cfg.split_half.wpv_plus if not pd.isna(sh_wpv) else False,
        sh_cqb >= val_cfg.split_half.cqb if not pd.isna(sh_cqb) else False,
        yoy_wpv >= val_cfg.yoy.wpv_plus if not pd.isna(yoy_wpv) else False,
        yoy_cqb >= val_cfg.yoy.cqb if not pd.isna(yoy_cqb) else False,
    ])

    if passes == 4:
        overall = "PASS"
    elif passes >= 2:
        overall = "NEEDS WORK"
    else:
        overall = "FAIL"

    print(f"\n{'='*50}")
    print(f" VALIDATION SUMMARY")
    print(f"{'='*50}")
    print(f"Split-Half Stability:")
    print(f"  wPV+     r={sh_wpv:.2f}  {_sym(sh_wpv, val_cfg.split_half.wpv_plus)}")
    print(f"  cQB      r={sh_cqb:.2f}  {_sym(sh_cqb, val_cfg.split_half.cqb)}")
    print(f"  EPA/play r={sh_epa:.2f}  (baseline)")
    print()
    print(f"Year-over-Year:")
    print(f"  wPV+     r={yoy_wpv:.2f}  {_sym(yoy_wpv, val_cfg.yoy.wpv_plus)}")
    print(f"  cQB      r={yoy_cqb:.2f}  {_sym(yoy_cqb, val_cfg.yoy.cqb)}")
    print(f"  EPA/play r={yoy_epa:.2f}  (baseline)")
    print()
    print(f"Predictive R\u00b2 (first-half \u2192 second-half ANY/A):")
    print(f"  wPV+     R\u00b2={pred_wpv:.2f}")
    print(f"  cQB      R\u00b2={pred_cqb:.2f}")
    print(f"  EPA/play R\u00b2={pred_epa:.2f}")
    print()
    print(f"Overall: {overall}")
    print(f"{'='*50}\n")
