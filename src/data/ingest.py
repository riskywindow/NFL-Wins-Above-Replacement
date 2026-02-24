"""Download and cache nflverse play-by-play data."""

from __future__ import annotations

import os
import ssl
from pathlib import Path

import certifi
import nfl_data_py as nfl
import pandas as pd

from src.data.schema import COL
from src.utils.config import DataConfig, project_root
from src.utils.io import read_parquet, write_parquet

# Fix SSL certificate verification on macOS
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()


def _cache_path(season: int, cache_dir: str) -> Path:
    """Return the parquet cache path for a given season."""
    return project_root() / cache_dir / f"pbp_{season}.parquet"


def download_pbp(seasons: list[int], cache_dir: str, force: bool = False) -> pd.DataFrame:
    """Download PBP data for the given seasons, caching as parquet.

    Args:
        seasons: List of NFL seasons to download.
        cache_dir: Directory to cache raw parquet files.
        force: If True, re-download even if cached file exists.

    Returns:
        Concatenated DataFrame of all requested seasons.
    """
    frames: list[pd.DataFrame] = []

    missing_seasons: list[int] = []
    for season in seasons:
        path = _cache_path(season, cache_dir)
        if path.exists() and not force:
            frames.append(read_parquet(path))
        else:
            missing_seasons.append(season)

    if missing_seasons:
        print(f"Downloading PBP data for seasons: {missing_seasons}")
        new_data = nfl.import_pbp_data(missing_seasons)

        for season in missing_seasons:
            season_df = new_data[new_data[COL.SEASON] == season].copy()
            path = _cache_path(season, cache_dir)
            write_parquet(season_df, path)
            frames.append(season_df)
            print(f"  Cached season {season} → {path}")

    df = pd.concat(frames, ignore_index=True)
    print(f"Loaded {len(df):,} plays across {len(seasons)} seasons")
    return df


def ingest(config: DataConfig, force: bool = False) -> pd.DataFrame:
    """Run the full ingest step using the data config.

    Args:
        config: DataConfig with seasons and cache_dir.
        force: If True, re-download even if cached.

    Returns:
        Raw PBP DataFrame.
    """
    return download_pbp(config.seasons, config.cache_dir, force=force)
