from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional
import pandas as pd


COLUMN_ALIASES: Dict[str, tuple[str, ...]] = {
    "timestamp": ("timestamp", "datetime", "date_time", "time", "date"),
    "open": ("open", "o"),
    "high": ("high", "h"),
    "low": ("low", "l"),
    "close": ("close", "c", "ltp"),
    "volume": ("volume", "vol", "qty", "traded_quantity"),
}


def _find_column(columns: list[str], aliases: tuple[str, ...]) -> Optional[str]:
    lowered = {c.lower().strip(): c for c in columns}
    for alias in aliases:
        if alias in lowered:
            return lowered[alias]
    return None


def normalize_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize common OHLC column names to:
    timestamp, open, high, low, close, volume

    If the source has a date column but no explicit time, the date is kept as
    a timestamp at midnight after parsing.
    """
    df = df.copy()
    original_columns = list(df.columns)

    rename_map = {}
    for target, aliases in COLUMN_ALIASES.items():
        found = _find_column(original_columns, aliases)
        if found is not None and found != target:
            rename_map[found] = target

    df = df.rename(columns=rename_map)

    if "timestamp" not in df.columns:
        raise ValueError(
            "Could not find a timestamp/date column. Expected one of: "
            + ", ".join(COLUMN_ALIASES["timestamp"])
        )

    for col in ["open", "high", "low", "close"]:
        if col not in df.columns:
            raise ValueError(f"Missing required OHLC column: {col}")

    if "volume" not in df.columns:
        df["volume"] = 0

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"]).copy()
    df = df.sort_values("timestamp").reset_index(drop=True)

    numeric_cols = ["open", "high", "low", "close", "volume"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["open", "high", "low", "close"]).copy()
    return df
