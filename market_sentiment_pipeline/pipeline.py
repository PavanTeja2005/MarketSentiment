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
