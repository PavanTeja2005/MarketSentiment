import pandas as pd

# ============================================================
# 🔹 LOAD DATA
# ============================================================
df = pd.read_csv(r"D:\BreakOutTrading\IntradayTrading\MarketSentiment\rawparameters.csv")
df["date"] = pd.to_datetime(df["date"], errors="coerce")

# ============================================================
# 🔹 MAP TO WORDS
# ============================================================

def map_shift(x):
    if x == 1:
        return "POSITIVE"
    elif x == -1:
        return "NEGATIVE"
    else:
        return "NEUTRAL"

def map_ext(x):
    if x == 1:
        return "POSITIVE"
    elif x == -1:
        return "NEGATIVE"
    else:
        return "NEUTRAL"

def map_extreme(row):
    score = row["buy_score"] - row["sell_score"]
    if score > 0.2:
        return "POSITIVE"
    elif score < -0.2:
        return "NEGATIVE"
    else:
        return "NEUTRAL"

df["range_shift_sentiment"] = df["range_shift_dir"].apply(map_shift)
df["range_extension_sentiment"] = df["range_ext_dir"].apply(map_ext)
df["extremes_sentiment"] = df.apply(map_extreme, axis=1)

# ============================================================
# 🔹 NEXT DAY SENTIMENT LOGIC (WORDS VERSION)
# ============================================================

def next_day_sentiment(s1, s2, s3):
    signals = [s1, s2, s3]

    count = {
        "POSITIVE": signals.count("POSITIVE"),
        "NEGATIVE": signals.count("NEGATIVE"),
        "NEUTRAL": signals.count("NEUTRAL")
    }

    # Majority wins
    if count["POSITIVE"] >= 2:
        return "POSITIVE"
    if count["NEGATIVE"] >= 2:
        return "NEGATIVE"
    if count["NEUTRAL"] >= 2:
        return "NEUTRAL"

    # Conflict → neutral
    return "NEUTRAL"

# ============================================================
# 🔹 APPLY (FORWARD LOOKING)
# ============================================================

df["market_sentiment"] = df.apply(
    lambda row: next_day_sentiment(
        row["range_shift_sentiment"],
        row["range_extension_sentiment"],
        row["extremes_sentiment"]
    ),
    axis=1
)

# ============================================================
# 🔹 OPTIONAL: ACTUAL NEXT DAY (FOR VALIDATION)
# ============================================================

def actual_map(x):
    if x == 1:
        return "POSITIVE"
    elif x == -1:
        return "NEGATIVE"
    else:
        return "NEUTRAL"

df["actual_next_day"] = df["range_shift_dir"].shift(-1).apply(actual_map)

# ============================================================
# 🔹 FINAL OUTPUT
# ============================================================

final = df[[
    "date",
    "range_shift_sentiment",
    "range_extension_sentiment",
    "extremes_sentiment",
    "market_sentiment",     # 🔥 prediction for next day
    "actual_next_day"       # optional ground truth
]]

output_path = r"D:\BreakOutTrading\IntradayTrading\MarketSentiment\market_sentiment_output.csv"
final.to_csv(output_path, index=False)

print("✅ Saved to:", output_path)
print(final.head())
