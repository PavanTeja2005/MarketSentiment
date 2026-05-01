from ohlc_standardizer import *
import pandas as pd
import numpy as np

# 🔹 Load + normalize
data = pd.read_csv(r"D:\Zerodha\Dhan\Nifty_data.csv")
data = normalize(data)

# Ensure datetime
data["timestamp"] = pd.to_datetime(data["timestamp"])

# Add helpers
data["date"] = data["timestamp"].dt.date
data["hour"] = data["timestamp"].dt.hour

print(data.head())


# ============================================================
# 📈 RANGE SHIFT
# ============================================================

daily = data.groupby("date").agg({
    "high": "max",
    "low": "min"
}).reset_index()

daily["prev_high"] = daily["high"].shift(1)
daily["prev_low"] = daily["low"].shift(1)

def sign(x):
    return np.sign(x)

daily["a"] = sign(daily["high"] - daily["prev_high"])
daily["b"] = sign(daily["low"] - daily["prev_low"])

daily["range_shift_dir"] = sign(daily["a"] + daily["b"])

# strength (missing piece you identified)
daily["range_shift_strength"] = (
    (daily["high"] - daily["prev_high"]).abs() +
    (daily["low"] - daily["prev_low"]).abs()
)


# ============================================================
# 📊 RANGE EXTENSION
# ============================================================

def compute_range_extension(day_df):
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

    return pd.Series({
        "range_ext_dir": direction,
        "range_ext_strength": strength
    })


range_ext = data.groupby("date").apply(compute_range_extension).reset_index()


# ============================================================
# 🔥 EXTREMES (Multi-Timeframe)
# ============================================================

# --- helper: wick calculations
def compute_wicks(df):
    df = df.copy()
    df["body"] = abs(df["close"] - df["open"])
    df["upper_wick"] = df["high"] - df[["open", "close"]].max(axis=1)
    df["lower_wick"] = df[["open", "close"]].min(axis=1) - df["low"]
    df["range"] = df["high"] - df["low"]

    df["upper_ratio"] = df["upper_wick"] / df["range"]
    df["lower_ratio"] = df["lower_wick"] / df["range"]

    return df


# --- extreme detection per day
def detect_extreme_score(day_df):
    df = compute_wicks(day_df)

    day_high = df["high"].max()
    day_low = df["low"].min()

    near_high = df[df["high"] >= day_high * 0.999]
    near_low = df[df["low"] <= day_low * 1.001]

    sell_score = near_high["upper_ratio"].max() if not near_high.empty else 0
    buy_score = near_low["lower_ratio"].max() if not near_low.empty else 0

    return sell_score, buy_score


# --- 5 min extremes
extreme_5 = data.groupby("date").apply(
    lambda x: pd.Series(detect_extreme_score(x), index=["sell_5", "buy_5"])
)


# --- 15 min resample
data_15 = (
    data.set_index("timestamp")
    .resample("15min")
    .agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum"
    })
    .dropna()
    .reset_index()
)

data_15["date"] = data_15["timestamp"].dt.date

extreme_15 = data_15.groupby("date").apply(
    lambda x: pd.Series(detect_extreme_score(x), index=["sell_15", "buy_15"])
)


# --- combine extremes
extreme = extreme_5.join(extreme_15)

# weighted score (5min more sensitive)
extreme["sell_score"] = 0.6 * extreme["sell_5"] + 0.4 * extreme["sell_15"]
extreme["buy_score"] = 0.6 * extreme["buy_5"] + 0.4 * extreme["buy_15"]

extreme = extreme.reset_index()


# ============================================================
# 🔗 FINAL MERGE
# ============================================================

final = daily.merge(range_ext, on="date")
final = final.merge(extreme, on="date")

print("\n🔥 FINAL OUTPUT")
print(final.head())

final.to_csv(r"D:\BreakOutTrading\IntradayTrading\MarketSentiment\rawparameters.csv")
