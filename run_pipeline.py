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
