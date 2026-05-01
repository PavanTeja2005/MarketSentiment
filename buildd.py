from pathlib import Path
import textwrap, json, os, zipfile, shutil, pandas as pd, numpy as np
base = Path('')

(base / 'market_sentiment_pipeline').mkdir(parents=True, exist_ok=True)

files = {}

files['market_sentiment_pipeline/__init__.py'] = '''\
"""Market sentiment pipeline package."""
__all__ = ["config", "pipeline"]
'''

files['market_sentiment_pipeline/config.py'] = '''\
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PipelineConfig:
    input_csv: Path
    output_dir: Path = Path("outputs")
    raw_subdir: str = "raw_parameters"
    sentiment_subdir: str = "sentiment"
    evaluation_subdir: str = "evaluation"

    @property
    def raw_parameters_dir(self) -> Path:
        return self.output_dir / self.raw_subdir

    @property
    def sentiment_dir(self) -> Path:
        return self.output_dir / self.sentiment_subdir

    @property
    def evaluation_dir(self) -> Path:
        return self.output_dir / self.evaluation_subdir

    @property
    def raw_parameters_path(self) -> Path:
        return self.raw_parameters_dir / "rawparameters.csv"

    @property
    def sentiment_output_path(self) -> Path:
        return self.sentiment_dir / "market_sentiment_output.csv"

    @property
    def evaluation_report_path(self) -> Path:
        return self.evaluation_dir / "evaluation_report.txt"
'''

files['market_sentiment_pipeline/io_utils.py'] = '''\
from __future__ import annotations

from pathlib import Path
import pandas as pd


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def ensure_output_dirs(*paths: Path) -> None:
    for path in paths:
        ensure_dir(path)


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    return pd.read_csv(path)


def write_csv(df: pd.DataFrame, path: Path) -> None:
    ensure_dir(path.parent)
    df.to_csv(path, index=False)


def write_text(text: str, path: Path) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")
'''

files['market_sentiment_pipeline/ohlc_standardizer.py'] = '''\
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
'''

files['market_sentiment_pipeline/indicators.py'] = '''\
from __future__ import annotations

import numpy as np
import pandas as pd


def sign(x):
    return np.sign(x)


def compute_daily_range_shift(data: pd.DataFrame) -> pd.DataFrame:
    daily = data.groupby("date").agg({"high": "max", "low": "min"}).reset_index()
    daily["prev_high"] = daily["high"].shift(1)
    daily["prev_low"] = daily["low"].shift(1)

    daily["a"] = sign(daily["high"] - daily["prev_high"])
    daily["b"] = sign(daily["low"] - daily["prev_low"])
    daily["range_shift_dir"] = sign(daily["a"] + daily["b"])
    daily["range_shift_strength"] = (
        (daily["high"] - daily["prev_high"]).abs()
        + (daily["low"] - daily["prev_low"]).abs()
    )

    return daily[["date", "range_shift_dir", "range_shift_strength"]]


def compute_range_extension(day_df: pd.DataFrame) -> pd.Series:
    first_hour_val = day_df["hour"].min()

    first = day_df[day_df["hour"] == first_hour_val]
    rest = day_df[day_df["hour"] != first_hour_val]

    if rest.empty:
        return pd.Series({"range_ext_dir": 0, "range_ext_strength": 0})

    fh = first["high"].max()
    fl = first["low"].min()

    rh = rest["high"].max()
    rl = rest["low"].min()

    a = np.sign(rh - fh)
    b = np.sign(rl - fl)

    direction = np.sign(a + b)
    strength = abs(rh - fh) + abs(rl - fl)

    return pd.Series({"range_ext_dir": direction, "range_ext_strength": strength})


def compute_wicks(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["body"] = (df["close"] - df["open"]).abs()
    df["upper_wick"] = df["high"] - df[["open", "close"]].max(axis=1)
    df["lower_wick"] = df[["open", "close"]].min(axis=1) - df["low"]
    df["range"] = df["high"] - df["low"]

    df["upper_ratio"] = np.where(df["range"] != 0, df["upper_wick"] / df["range"], 0)
    df["lower_ratio"] = np.where(df["range"] != 0, df["lower_wick"] / df["range"], 0)
    return df


def detect_extreme_score(day_df: pd.DataFrame) -> tuple[float, float]:
    df = compute_wicks(day_df)

    day_high = df["high"].max()
    day_low = df["low"].min()

    near_high = df[df["high"] >= day_high * 0.999]
    near_low = df[df["low"] <= day_low * 1.001]

    sell_score = float(near_high["upper_ratio"].max()) if not near_high.empty else 0.0
    buy_score = float(near_low["lower_ratio"].max()) if not near_low.empty else 0.0

    return sell_score, buy_score


def compute_extremes(data: pd.DataFrame) -> pd.DataFrame:
    extreme_5 = data.groupby("date").apply(
        lambda x: pd.Series(detect_extreme_score(x), index=["sell_5", "buy_5"])
    )

    data_15 = (
        data.set_index("timestamp")
        .resample("15min")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        .dropna()
        .reset_index()
    )
    data_15["date"] = data_15["timestamp"].dt.date

    extreme_15 = data_15.groupby("date").apply(
        lambda x: pd.Series(detect_extreme_score(x), index=["sell_15", "buy_15"])
    )

    extreme = extreme_5.join(extreme_15)
    extreme["sell_score"] = 0.6 * extreme["sell_5"] + 0.4 * extreme["sell_15"]
    extreme["buy_score"] = 0.6 * extreme["buy_5"] + 0.4 * extreme["buy_15"]
    return extreme.reset_index()
'''

files['market_sentiment_pipeline/sentiment.py'] = '''\
from __future__ import annotations

import pandas as pd


def map_shift(x):
    if x == 1:
        return "POSITIVE"
    if x == -1:
        return "NEGATIVE"
    return "NEUTRAL"


def map_extreme_from_score(row):
    score = row["buy_score"] - row["sell_score"]
    if score > 0.2:
        return "POSITIVE"
    if score < -0.2:
        return "NEGATIVE"
    return "NEUTRAL"


def next_day_sentiment(s1, s2, s3):
    signals = [s1, s2, s3]
    count = {
        "POSITIVE": signals.count("POSITIVE"),
        "NEGATIVE": signals.count("NEGATIVE"),
        "NEUTRAL": signals.count("NEUTRAL"),
    }

    if count["POSITIVE"] >= 2:
        return "POSITIVE"
    if count["NEGATIVE"] >= 2:
        return "NEGATIVE"
    if count["NEUTRAL"] >= 2:
        return "NEUTRAL"
    return "NEUTRAL"


def build_sentiment_frame(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.copy()

    df["range_shift_sentiment"] = df["range_shift_dir"].apply(map_shift)
    df["range_extension_sentiment"] = df["range_ext_dir"].apply(map_shift)
    df["extremes_sentiment"] = df.apply(map_extreme_from_score, axis=1)

    df["market_sentiment"] = df.apply(
        lambda row: next_day_sentiment(
            row["range_shift_sentiment"],
            row["range_extension_sentiment"],
            row["extremes_sentiment"],
        ),
        axis=1,
    )

    df["actual_next_day"] = df["range_shift_dir"].shift(-1).apply(map_shift)

    return df[
        [
            "date",
            "range_shift_sentiment",
            "range_extension_sentiment",
            "extremes_sentiment",
            "market_sentiment",
            "actual_next_day",
        ]
    ]
'''

files['market_sentiment_pipeline/evaluation.py'] = '''\
from __future__ import annotations

import pandas as pd


def evaluate_sentiment(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    eval_df = df.dropna(subset=["actual_next_day"]).copy()

    for col in ["market_sentiment", "actual_next_day"]:
        eval_df[col] = eval_df[col].astype(str).str.strip()

    eval_df["match"] = eval_df["market_sentiment"] == eval_df["actual_next_day"]

    total = len(eval_df)
    correct = int(eval_df["match"].sum())
    accuracy = correct / total if total > 0 else 0.0

    conf_matrix = pd.crosstab(eval_df["market_sentiment"], eval_df["actual_next_day"])
    conf_pct = conf_matrix.div(conf_matrix.sum(axis=1), axis=0) * 100

    report_lines = []
    report_lines.append("=" * 30)
    report_lines.append("OVERALL PERFORMANCE")
    report_lines.append("=" * 30)
    report_lines.append(f"Total Days      : {total}")
    report_lines.append(f"Correct Matches : {correct}")
    report_lines.append(f"Wrong Matches   : {total - correct}")
    report_lines.append(f"Accuracy        : {round(accuracy * 100, 2)} %")

    report_lines.append("")
    report_lines.append("=" * 30)
    report_lines.append("CONFUSION MATRIX (COUNTS)")
    report_lines.append("=" * 30)
    report_lines.append(str(conf_matrix))

    report_lines.append("")
    report_lines.append("=" * 30)
    report_lines.append("CONFUSION MATRIX (%)")
    report_lines.append("=" * 30)
    report_lines.append(str(conf_pct.round(2)))

    report_lines.append("")
    report_lines.append("=" * 30)
    report_lines.append("PER SENTIMENT ANALYSIS")
    report_lines.append("=" * 30)

    for sentiment in ["POSITIVE", "NEGATIVE", "NEUTRAL"]:
        subset = eval_df[eval_df["market_sentiment"] == sentiment]
        if len(subset) == 0:
            report_lines.append(f"{sentiment}: No data")
            continue
        correct_cls = int((subset["actual_next_day"] == sentiment).sum())
        total_cls = len(subset)
        report_lines.append(f"{sentiment}:")
        report_lines.append(f"  Total Predictions : {total_cls}")
        report_lines.append(f"  Correct           : {correct_cls}")
        report_lines.append(f"  Accuracy          : {round((correct_cls / total_cls) * 100, 2)}%")

    report_lines.append("")
    report_lines.append("=" * 30)
    report_lines.append("MISCLASSIFICATIONS (TOP 10)")
    report_lines.append("=" * 30)
    cols = [c for c in ["date", "market_sentiment", "actual_next_day"] if c in eval_df.columns]
    report_lines.append(str(eval_df[eval_df["match"] == False][cols].head(10)))

    report_lines.append("")
    report_lines.append("=" * 30)
    report_lines.append("ACTIONABLE INSIGHT")
    report_lines.append("=" * 30)

    pos = eval_df[eval_df["market_sentiment"] == "POSITIVE"]
    neg = eval_df[eval_df["market_sentiment"] == "NEGATIVE"]

    pos_win = (pos["actual_next_day"] == "POSITIVE").mean() if len(pos) else 0.0
    neg_win = (neg["actual_next_day"] == "NEGATIVE").mean() if len(neg) else 0.0

    report_lines.append(f"POSITIVE trades win rate: {round(pos_win * 100, 2)}%")
    report_lines.append(f"NEGATIVE trades win rate: {round(neg_win * 100, 2)}%")

    return eval_df, "\n".join(report_lines)
'''

files['market_sentiment_pipeline/pipeline.py'] = '''\
from __future__ import annotations

from pathlib import Path
import pandas as pd

from .config import PipelineConfig
from .evaluation import evaluate_sentiment
from .indicators import compute_daily_range_shift, compute_extremes, compute_range_extension
from .io_utils import ensure_output_dirs, read_csv, write_csv, write_text
from .ohlc_standardizer import normalize_ohlc
from .sentiment import build_sentiment_frame


def build_raw_parameters(data: pd.DataFrame) -> pd.DataFrame:
    df = data.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"]).copy()
    df["date"] = df["timestamp"].dt.date
    df["hour"] = df["timestamp"].dt.hour

    daily_range_shift = compute_daily_range_shift(df)

    range_ext = (
        df.groupby("date")
        .apply(compute_range_extension)
        .reset_index()
    )

    extreme = compute_extremes(df)

    final = daily_range_shift.merge(range_ext, on="date", how="inner")
    final = final.merge(extreme, on="date", how="inner")
    final = final.sort_values("date").reset_index(drop=True)

    return final


def run_pipeline(input_csv: Path, output_dir: Path = Path("outputs")) -> dict[str, Path]:
    config = PipelineConfig(input_csv=Path(input_csv), output_dir=Path(output_dir))
    ensure_output_dirs(config.raw_parameters_dir, config.sentiment_dir, config.evaluation_dir)

    source_df = read_csv(config.input_csv)
    standardized = normalize_ohlc(source_df)

    raw_parameters = build_raw_parameters(standardized)
    write_csv(raw_parameters, config.raw_parameters_path)

    sentiment_df = build_sentiment_frame(raw_parameters)
    write_csv(sentiment_df, config.sentiment_output_path)

    eval_df, report = evaluate_sentiment(sentiment_df)
    write_text(report, config.evaluation_report_path)

    return {
        "raw_parameters": config.raw_parameters_path,
        "sentiment_output": config.sentiment_output_path,
        "evaluation_report": config.evaluation_report_path,
    }
'''

files['run_pipeline.py'] = '''\
from __future__ import annotations

import argparse
from pathlib import Path

from market_sentiment_pipeline.pipeline import run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Build raw parameters and sentiment outputs from an OHLC CSV.")
    parser.add_argument("input_csv", type=Path, help="Path to the source OHLC CSV file")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory where raw parameters and sentiment files will be stored",
    )
    args = parser.parse_args()

    paths = run_pipeline(args.input_csv, args.output_dir)

    print("Pipeline complete.")
    for name, path in paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
'''

files['requirements.txt'] = '''\
pandas>=2.0
numpy>=1.24
'''

files['README.md'] = '''\
# Market Sentiment Pipeline

This project converts an OHLC CSV into:

- `outputs/raw_parameters/rawparameters.csv`
- `outputs/sentiment/market_sentiment_output.csv`
- `outputs/evaluation/evaluation_report.txt`

## Run

```bash
python run_pipeline.py path/to/your.csv --output-dir outputs

'''
for file in files:
	with open(file, "w") as f:
		f.write(files[file])
