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

    upcount = (rest["close"] > fh).sum()
    downcount = (rest["close"] < fl).sum()

    up_extension = upcount/(rest.shape[0])
    down_extension = downcount/(rest.shape[0])

    return pd.Series({"up_extension": up_extension, "down_extension": down_extension})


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
    extreme["sell_score"] = extreme["sell_15"] # 0.6 * extreme["sell_5"] + 0.4 * extreme["sell_15"]
    extreme["buy_score"] = extreme["buy_15"] # 0.6 * extreme["buy_5"] + 0.4 * extreme["buy_15"]
    return extreme.reset_index()
