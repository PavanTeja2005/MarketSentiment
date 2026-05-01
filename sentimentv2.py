
import pandas as pd

# ============================================================
# 🔹 LOAD DATA
# ============================================================
df = pd.read_csv(r"D:\BreakOutTrading\IntradayTrading\MarketSentiment\rawparameters.csv")
df["date"] = pd.to_datetime(df["date"], errors="coerce")

# ============================================================
# 🔹 MAP RAW → HUMAN SENTIMENT
# ============================================================

def map_shift(x):
    if x == 1:
        return "POSITIVE"
    elif x == -1:
        return "NEGATIVE"
    else:
        return "NEUTRAL"

def map_extension(x):
    if x == 1:
        return "POSITIVE"
    elif x == -1:
        return "NEGATIVE"
    else:
        return "NEUTRAL"

def map_extreme(row):
    score = row["buy_score"] - row["sell_score"]

    # 🔥 tighter threshold → reduces noise
    if score > 0.25:
        return "POSITIVE"
    elif score < -0.25:
        return "NEGATIVE"
    else:
        return "NEUTRAL"

# Apply mappings
df["range_shift_sentiment"] = df["range_shift_dir"].apply(map_shift)
df["range_extension_sentiment"] = df["range_ext_dir"].apply(map_extension)
df["extremes_sentiment"] = df.apply(map_extreme, axis=1)

# ============================================================
# 🔹 WEIGHTED DECISION LOGIC (CORE FIX)
# ============================================================

def next_day_sentiment(s1, s2, s3):
    """
    Weighted logic:
    - Range Shift → strongest (structure)
    - Extension → medium
    - Extremes → micro behavior
    """

    mapping = {
        "POSITIVE": 1,
        "NEGATIVE": -1,
        "NEUTRAL": 0
    }

    score = 0

    # 🔥 weights (IMPORTANT)
    score += 2 * mapping[s1]   # shift (most important)
    score += 1 * mapping[s2]   # extension
    score += 1 * mapping[s3]   # extremes

    # Decision
    if score >= 2:
        return "POSITIVE"
    elif score <= -2:
        return "NEGATIVE"
    else:
        return "NEUTRAL"

# ============================================================
# 🔹 APPLY MODEL (FORWARD LOOKING)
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
# 🔹 ACTUAL NEXT DAY (FOR EVALUATION)
# ============================================================

def map_actual(x):
    if x == 1:
        return "POSITIVE"
    elif x == -1:
        return "NEGATIVE"
    else:
        return "NEUTRAL"

df["actual_next_day"] = df["range_shift_dir"].shift(-1).apply(map_actual)

# ============================================================
# 🔹 FINAL OUTPUT
# ============================================================

final = df[[
    "date",
    "range_shift_sentiment",
    "range_extension_sentiment",
    "extremes_sentiment",
    "market_sentiment",   # 🔥 prediction for next day
    "actual_next_day"
]]

output_path = r"D:\BreakOutTrading\IntradayTrading\MarketSentiment\market_sentiment_output.csv"
final.to_csv(output_path, index=False)

print("\n✅ sentiment_v2 completed")
print("Saved to:", output_path)
print("\nSample:")
print(final.head())
