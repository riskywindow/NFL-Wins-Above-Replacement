"""Thin wrappers for reading/writing parquet and CSV with consistent settings."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def read_parquet(path: str | Path) -> pd.DataFrame:
    """Read a parquet file into a pandas DataFrame."""
    return pd.read_parquet(Path(path))


def write_parquet(df: pd.DataFrame, path: str | Path) -> None:
    """Write a DataFrame to parquet, creating parent directories as needed."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(p, index=False, engine="pyarrow")


def write_csv(df: pd.DataFrame, path: str | Path) -> None:
    """Write a DataFrame to CSV, creating parent directories as needed."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False)


def read_csv(path: str | Path) -> pd.DataFrame:
    """Read a CSV file into a pandas DataFrame."""
    return pd.read_csv(Path(path))
