"""YAML config loader. All modules import config values from here."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_CONFIG_DIR = _PROJECT_ROOT / "config"


def _load_yaml(name: str) -> dict:
    path = _CONFIG_DIR / name
    with open(path) as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Typed config dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DataConfig:
    seasons: list[int]
    cache_dir: str
    processed_dir: str
    fmt: str
    season_types: list[str]


@dataclass(frozen=True)
class FilterConfig:
    exclude_garbage_time: bool
    garbage_time_wp_lower: float
    garbage_time_wp_upper: float
    exclude_kneel_downs: bool
    exclude_spikes: bool
    minimum_dropbacks: int
    minimum_carries: int


@dataclass(frozen=True)
class PipelineConfig:
    filters: FilterConfig
    play_types_offensive: list[str]


@dataclass(frozen=True)
class BucketConfig:
    short_comp_max: int
    med_comp_max: int
    td_deep_min: int
    rush_short_max: int
    rush_med_max: int
    scramble_pos_min: int


@dataclass(frozen=True)
class NormalizationConfig:
    target_mean: float


@dataclass(frozen=True)
class CalibrationConfig:
    calibration_seasons: list[int]
    min_bucket_sample: int


@dataclass(frozen=True)
class WeightsConfig:
    calibration: CalibrationConfig
    normalization: NormalizationConfig
    buckets: BucketConfig
    yoy_shift_threshold: float
    weights_dir: str


@dataclass(frozen=True)
class SplitHalfThresholds:
    wpv_plus: float
    cqb: float
    cpoe_ours: float


@dataclass(frozen=True)
class YoYThresholds:
    wpv_plus: float
    cqb: float


@dataclass(frozen=True)
class DiscriminationThresholds:
    cohens_d_elite_repl: float
    cohens_d_elite_starter: float


@dataclass(frozen=True)
class PlotConfig:
    dpi: int
    single_figsize: tuple
    multi_figsize: tuple
    style: str
    palette: str
    our_color: str
    comparison_color: str
    fail_color: str


@dataclass(frozen=True)
class ValidationConfig:
    seasons: list[int]
    min_dropbacks_full: int
    min_dropbacks_half: int
    first_half_max_week: int
    output_dir: str
    split_half: SplitHalfThresholds
    yoy: YoYThresholds
    discrimination_thresholds: DiscriminationThresholds
    replacement_min_dropbacks: int
    elite_top_passer_rating: int
    elite_top_passing_yards: int
    plots: PlotConfig


@dataclass(frozen=True)
class ModelConfig:
    model_type: str
    features: list[str]
    cv_folds: int
    holdout_latest_season: bool
    regularization_C: float
    random_seed: int = 42
    model_path: str = "output/models/cpoe_model.pkl"
    eval_path: str = "output/models/cpoe_eval.json"


@dataclass(frozen=True)
class XYACConfig:
    model_type: str
    features: list[str]
    alpha: float
    cv_folds: int
    model_path: str = "output/models/xyac_model.pkl"
    eval_path: str = "output/models/xyac_eval.json"


@dataclass(frozen=True)
class CQBConfig:
    cpoe_weight: float
    exclude_screens: bool
    exclude_garbage_time: bool
    min_dropbacks: int
    # New v2 fields
    yac_method: str = "partial"           # "partial", "full", "none"
    pressure_adjustment: bool = False
    formula_version: str = "v2"           # "v1" or "v2"
    # v1 legacy fields (used when formula_version="v1" or pressure_adjustment=True)
    sack_penalty_weight: float = -0.5
    int_penalty_weight: float = -0.8
    pressure_shrinkage_k: int = 30
    min_pressured_dropbacks: int = 30
    # xYAC sub-config
    xyac: XYACConfig | None = None


# ---------------------------------------------------------------------------
# Tier 3 config dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OpponentAdjustmentConfig:
    method: str = "ridge"                  # "ridge" or "iterative"
    alpha: float = 100.0                   # ridge regularization strength
    target_variable: str = "wpv_partial_yac"
    include_home_advantage: bool = True
    min_plays_per_qb: int = 100
    min_plays_per_defense: int = 200


@dataclass(frozen=True)
class ReplacementLevelConfig:
    method: str = "dropback_threshold"     # "dropback_threshold" or "draft_capital"
    max_dropbacks: int = 200
    min_dropbacks: int = 30
    pool_across_seasons: bool = True


@dataclass(frozen=True)
class WinsConfig:
    points_per_marginal_win: float = 22.5
    derive_empirically: bool = True
    empirical_seasons: list = None
    max_deviation_from_default: float = 0.15

    def __post_init__(self):
        if self.empirical_seasons is None:
            object.__setattr__(self, "empirical_seasons",
                               [2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024])


@dataclass(frozen=True)
class Tier3Config:
    opponent_adjustment: OpponentAdjustmentConfig
    replacement_level: ReplacementLevelConfig
    wins: WinsConfig


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_data_config() -> DataConfig:
    """Load data_config.yaml and return a typed DataConfig."""
    raw = _load_yaml("data_config.yaml")["data"]
    return DataConfig(
        seasons=raw["seasons"],
        cache_dir=raw["cache_dir"],
        processed_dir=raw["processed_dir"],
        fmt=raw["format"],
        season_types=raw.get("season_types", ["REG", "POST"]),
    )


def load_pipeline_config() -> PipelineConfig:
    """Load pipeline_config.yaml and return a typed PipelineConfig."""
    raw = _load_yaml("pipeline_config.yaml")
    f = raw["filters"]
    return PipelineConfig(
        filters=FilterConfig(
            exclude_garbage_time=f["exclude_garbage_time"],
            garbage_time_wp_lower=f["garbage_time_wp_lower"],
            garbage_time_wp_upper=f["garbage_time_wp_upper"],
            exclude_kneel_downs=f["exclude_kneel_downs"],
            exclude_spikes=f["exclude_spikes"],
            minimum_dropbacks=f["minimum_dropbacks"],
            minimum_carries=f["minimum_carries"],
        ),
        play_types_offensive=raw["play_types"]["offensive"],
    )


def load_weights_config() -> WeightsConfig:
    """Load weights_config.yaml and return a typed WeightsConfig."""
    raw = _load_yaml("weights_config.yaml")
    b = raw["buckets"]
    return WeightsConfig(
        calibration=CalibrationConfig(
            calibration_seasons=raw["calibration"]["calibration_seasons"],
            min_bucket_sample=raw["calibration"]["min_bucket_sample"],
        ),
        normalization=NormalizationConfig(
            target_mean=raw["normalization"]["target_mean"],
        ),
        buckets=BucketConfig(
            short_comp_max=b["short_comp_max"],
            med_comp_max=b["med_comp_max"],
            td_deep_min=b["td_deep_min"],
            rush_short_max=b["rush_short_max"],
            rush_med_max=b["rush_med_max"],
            scramble_pos_min=b["scramble_pos_min"],
        ),
        yoy_shift_threshold=raw["yoy_shift_threshold"],
        weights_dir=raw["output"]["weights_dir"],
    )


def load_model_config() -> ModelConfig:
    """Load model_config.yaml and return a typed ModelConfig."""
    raw = _load_yaml("model_config.yaml")["cpoe_model"]
    t = raw["training"]
    o = raw.get("output", {})
    return ModelConfig(
        model_type=raw["model_type"],
        features=raw["features"],
        cv_folds=t["cv_folds"],
        holdout_latest_season=t["holdout_latest_season"],
        regularization_C=t["regularization_C"],
        random_seed=t.get("random_seed", 42),
        model_path=o.get("model_path", "output/models/cpoe_model.pkl"),
        eval_path=o.get("eval_path", "output/models/cpoe_eval.json"),
    )


def load_cqb_config() -> CQBConfig:
    """Load cQB config from model_config.yaml."""
    full = _load_yaml("model_config.yaml")
    raw = full["cqb"]

    # Load xYAC sub-config
    xyac_raw = raw.get("xyac", {})
    xyac_out = raw.get("xyac_output", {})
    xyac_cfg = XYACConfig(
        model_type=xyac_raw.get("model_type", "ridge"),
        features=xyac_raw.get("features", [
            "air_yards", "air_yards_squared", "pass_location",
            "down", "ydstogo", "shotgun",
        ]),
        alpha=xyac_raw.get("alpha", 1.0),
        cv_folds=xyac_raw.get("cv_folds", 5),
        model_path=xyac_out.get("model_path", "output/models/xyac_model.pkl"),
        eval_path=xyac_out.get("eval_path", "output/models/xyac_eval.json"),
    )

    # Load v1 legacy weights from cqb_v1 section if present
    v1_raw = full.get("cqb_v1", {})
    pressure_raw = full.get("pressure_adjustment", {})

    return CQBConfig(
        cpoe_weight=raw["cpoe_weight"],
        exclude_screens=raw["exclude_screens"],
        exclude_garbage_time=raw["exclude_garbage_time"],
        min_dropbacks=raw["min_dropbacks"],
        yac_method=raw.get("yac_method", "full"),
        pressure_adjustment=raw.get("pressure_adjustment", True),
        formula_version=raw.get("formula_version", "v1"),
        sack_penalty_weight=v1_raw.get("sack_penalty_weight", raw.get("sack_penalty_weight", -0.5)),
        int_penalty_weight=v1_raw.get("int_penalty_weight", raw.get("int_penalty_weight", -0.8)),
        pressure_shrinkage_k=pressure_raw.get("pressure_shrinkage_k", raw.get("pressure_shrinkage_k", 30)),
        min_pressured_dropbacks=pressure_raw.get("min_pressured_dropbacks", raw.get("min_pressured_dropbacks", 30)),
        xyac=xyac_cfg,
    )


def load_validation_config() -> ValidationConfig:
    """Load validation_config.yaml and return a typed ValidationConfig."""
    raw = _load_yaml("validation_config.yaml")["validation"]
    t = raw["thresholds"]
    d = raw["discrimination"]
    p = raw["plots"]
    return ValidationConfig(
        seasons=raw["seasons"],
        min_dropbacks_full=raw["min_dropbacks_full"],
        min_dropbacks_half=raw["min_dropbacks_half"],
        first_half_max_week=raw["first_half_max_week"],
        output_dir=raw["output_dir"],
        split_half=SplitHalfThresholds(
            wpv_plus=t["split_half"]["wpv_plus"],
            cqb=t["split_half"]["cqb"],
            cpoe_ours=t["split_half"]["cpoe_ours"],
        ),
        yoy=YoYThresholds(
            wpv_plus=t["year_over_year"]["wpv_plus"],
            cqb=t["year_over_year"]["cqb"],
        ),
        discrimination_thresholds=DiscriminationThresholds(
            cohens_d_elite_repl=t["discrimination"]["cohens_d_elite_repl"],
            cohens_d_elite_starter=t["discrimination"]["cohens_d_elite_starter"],
        ),
        replacement_min_dropbacks=d["replacement_min_dropbacks"],
        elite_top_passer_rating=d["elite_top_passer_rating"],
        elite_top_passing_yards=d["elite_top_passing_yards"],
        plots=PlotConfig(
            dpi=p["dpi"],
            single_figsize=tuple(p["single_figsize"]),
            multi_figsize=tuple(p["multi_figsize"]),
            style=p["style"],
            palette=p["palette"],
            our_color=p["our_color"],
            comparison_color=p["comparison_color"],
            fail_color=p["fail_color"],
        ),
    )


def load_tier3_config() -> Tier3Config:
    """Load Tier 3 config from model_config.yaml."""
    full = _load_yaml("model_config.yaml")

    oa_raw = full.get("opponent_adjustment", {})
    rl_raw = full.get("replacement_level", {})
    w_raw = full.get("wins", {})

    return Tier3Config(
        opponent_adjustment=OpponentAdjustmentConfig(
            method=oa_raw.get("method", "ridge"),
            alpha=float(oa_raw.get("alpha", 100.0)),
            target_variable=oa_raw.get("target_variable", "wpv_partial_yac"),
            include_home_advantage=oa_raw.get("include_home_advantage", True),
            min_plays_per_qb=oa_raw.get("min_plays_per_qb", 100),
            min_plays_per_defense=oa_raw.get("min_plays_per_defense", 200),
        ),
        replacement_level=ReplacementLevelConfig(
            method=rl_raw.get("method", "dropback_threshold"),
            max_dropbacks=rl_raw.get("max_dropbacks", 200),
            min_dropbacks=rl_raw.get("min_dropbacks", 30),
            pool_across_seasons=rl_raw.get("pool_across_seasons", True),
        ),
        wins=WinsConfig(
            points_per_marginal_win=float(w_raw.get("points_per_marginal_win", 22.5)),
            derive_empirically=w_raw.get("derive_empirically", True),
            empirical_seasons=w_raw.get("empirical_seasons",
                                        [2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024]),
            max_deviation_from_default=float(w_raw.get("max_deviation_from_default", 0.15)),
        ),
    )


def project_root() -> Path:
    """Return the absolute path to the project root directory."""
    return _PROJECT_ROOT
