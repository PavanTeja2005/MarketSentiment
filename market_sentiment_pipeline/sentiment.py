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
