# Gridiron Metrics

Context-free NFL player evaluation metrics inspired by baseball analytics. Gridiron Metrics applies the principles behind wOBA (fixed linear weights) and FIP (isolation of individual contribution) to football, producing three tiered metrics that measure quarterback quality independent of game situation, supporting cast, and schedule strength.

## The Metrics

- **wPV+** (Weighted Play Value Plus) — A fixed-weight rate stat that assigns each play outcome an empirical point value derived from next-score data, indexed to league average (100 = average). The football equivalent of wRC+.
- **cQB** (Context-Free QB Index) — Isolates the QB's personal contribution by stripping scheme-created YAC via an Expected YAC model and adding a CPOE (Completion Probability Over Expected) bonus. The football equivalent of FIP.
- **WINS** (Wins over Individual at Nexus of Schedule) — Converts cQB into a counting stat, adjusts for opponent quality via ridge regression, subtracts replacement-level production, and expresses the result in wins. The football equivalent of WAR.

## Headline Result

cQB achieves a split-half stability of **r = 0.470**, the highest of any QB metric tested — beating EPA/play (0.411), passer rating (0.441), and ANY/A (0.451). wPV+ is the **best single predictor of second-half ANY/A** (R² = 0.2084), outperforming EPA/play (0.1818).

These figures are outputs from the validation pipeline described in [METHODOLOGY.md](METHODOLOGY.md). Generated datasets and result artifacts are not committed; reproduce them from the public nflverse source with the commands below.

## Quick Start

```bash
# Clone and install
git clone https://github.com/riskywindow/NFL-Wins-Above-Replacement.git
cd NFL-Wins-Above-Replacement
pip install -e ".[dev]"

# Run the full pipeline (Tiers 1-2 with validation)
python scripts/run_pipeline.py --seasons 2016-2024 --tier 2 --validate

# Run Tier 3 (opponent adjustment + WINS)
python scripts/run_pipeline.py --seasons 2016-2024 --tier 3

# Validation only
python scripts/run_pipeline.py --validate-only

# Export leaderboards
python scripts/export_leaderboards.py --season 2024
```

Outputs are written to `output/`:
- `output/weights/` — Calibrated weight tables
- `output/leaderboards/` — Season and career leaderboards (CSV)
- `output/validation/` — Validation results, plots, and reports
- `output/metrics/` — Player-level metric tables and defense ratings

## Full Methodology

See [METHODOLOGY.md](METHODOLOGY.md) for the complete methodology writeup, including design philosophy, calibration details, validation results, and technical appendix.

## Dependencies

Requires Python >= 3.11.

```
nfl-data-py>=0.3.0
pandas>=2.0
polars>=0.20
pyarrow>=14.0
scikit-learn>=1.3
xgboost>=2.0
scipy>=1.11
pyyaml>=6.0
matplotlib>=3.8
seaborn>=0.13
click>=8.0
```

Optional:
- API: `fastapi>=0.100`, `uvicorn>=0.23`
- Dev: `pytest>=7.0`, `jupyter>=1.0`, `ruff>=0.1`

## Data Source

All data comes from [nflverse](https://github.com/nflverse/nflverse-data) play-by-play via `nfl_data_py`. No proprietary data is required for the base pipeline.

## Project Structure

```
gridiron-metrics/
├── config/           # YAML configuration (weights, models, pipeline, validation)
├── src/
│   ├── data/         # Ingest and cleaning
│   ├── features/     # Play classification and feature engineering
│   ├── tier1/        # wPV weight calibration and computation
│   ├── tier2/        # CPOE model, xYAC model, cQB assembly
│   ├── tier3/        # Opponent adjustment, replacement level, WINS
│   ├── validation/   # Split-half, year-over-year, predictive, discrimination tests
│   └── utils/        # Config loader, I/O helpers, constants
├── scripts/          # CLI pipeline and export scripts
├── tests/            # Unit and integration tests
├── output/           # Generated weights, metrics, leaderboards, validation
└── data/             # Cached raw and processed play-by-play data
```

## License

No license has been selected. The repository is available for inspection, but no reuse license is granted.
