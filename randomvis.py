import pandas as pd
import mplfinance as mpf
from ohlc_standardizer import *
import pandas as pd

def interpret_market(row):
    shift = row["range_shift_dir"]
    ext = row["range_ext_dir"]
    sell = row["sell_score"]
    buy = row["buy_score"]

    # ------------------------------------------------------------
    # 📈 RANGE SHIFT
    # ------------------------------------------------------------
    if shift == 1:
        shift_sent = "POSITIVE"
    elif shift == -1:
        shift_sent = "NEGATIVE"
    else:
        shift_sent = "NEUTRAL"

    shift_score = int(shift)  # -1, 0, +1

    # ------------------------------------------------------------
    # 📊 RANGE EXTENSION
    # ------------------------------------------------------------
    if ext == 1:
        ext_sent = "POSITIVE"
    elif ext == -1:
        ext_sent = "NEGATIVE"
    else:
        ext_sent = "NEUTRAL"

    ext_score = int(ext)  # -1, 0, +1

    # ------------------------------------------------------------
    # 🔥 EXTREMES
    # ------------------------------------------------------------
    extreme_score = round(buy - sell, 3)

    if extreme_score > 0.2:
        extreme_sent = "BUYING PRESSURE"
    elif extreme_score < -0.2:
        extreme_sent = "SELLING PRESSURE"
    else:
        extreme_sent = "BALANCED"

    # ------------------------------------------------------------
    # 🧠 RETURN STRUCTURED OUTPUT
    # ------------------------------------------------------------
    return {
        "range_shift": {
            "sentiment": shift_sent,
            "score": shift_score
        },
        "range_extension": {
            "sentiment": ext_sent,
            "score": ext_score
        },
        "extremes": {
            "sentiment": extreme_sent,
            "score": extreme_score
        }
    }
import pandas as pd
import mplfinance as mpf


def plot_day_pair(
    ohlc_df,
    current_date,
    params_df=None,
    date_col="date",
    timestamp_col="timestamp",
    show_volume=True
):
    # ============================================================
    # 🔹 PREP
    # ============================================================
    ohlc_df[timestamp_col] = pd.to_datetime(ohlc_df[timestamp_col])
    ohlc_df[date_col] = ohlc_df[timestamp_col].dt.date

    dates = sorted(ohlc_df[date_col].unique())

    if current_date not in dates:
        print(f"❌ Date {current_date} not found")
        return

    idx = dates.index(current_date)

    if idx == 0:
        print("⚠️ No previous day available")
        return

    prev_date = dates[idx - 1]

    prev_df = ohlc_df[ohlc_df[date_col] == prev_date]
    curr_df = ohlc_df[ohlc_df[date_col] == current_date]

    combined = pd.concat([prev_df, curr_df]).copy()
    combined = combined.set_index(timestamp_col).dropna()

    if combined.empty:
        print("⚠️ No data")
        return

    # ============================================================
    # 🧠 SENTIMENT PRINT
    # ============================================================
    if params_df is not None:
        params_df["date"] = pd.to_datetime(params_df["date"], errors="coerce").dt.date
        row = params_df[params_df["date"] == current_date]

        print("\n==============================")
        print(f"DATE: {current_date}")
        print("==============================")

        if not row.empty:
            r = row.iloc[0]
            print(r)

            print("\n================================")
            print("Sentiment Interpretation")
            print("================================")

            result = interpret_market(r)

            print(f"Range Shift      : {result['range_shift']['sentiment']} "
                  f"(score: {result['range_shift']['score']})")

            print(f"Range Extension  : {result['range_extension']['sentiment']} "
                  f"(score: {result['range_extension']['score']})")

            print(f"Extremes         : {result['extremes']['sentiment']} "
                  f"(score: {result['extremes']['score']})")

        else:
            print("⚠️ No params found")

    # ============================================================
    # 📊 FIRST HOUR BOX
    # ============================================================
    curr_df = curr_df.copy()
    curr_df = curr_df.set_index(timestamp_col)
    curr_df["hour"] = curr_df.index.hour

    first_hour_val = curr_df["hour"].min()
    first_hour_df = curr_df[curr_df["hour"] == first_hour_val]

    if not first_hour_df.empty:
        fh_start = first_hour_df.index.min()
        fh_end = first_hour_df.index.max()
        fh_high = first_hour_df["high"].max()
        fh_low = first_hour_df["low"].min()
    else:
        fh_start = fh_end = fh_high = fh_low = None

    # ============================================================
    # 📈 PLOT WITH EXTRAS
    # ============================================================
    fig, axes = mpf.plot(
        combined,
        type="candle",
        style="charles",
        title=f"Prev: {prev_date} | Curr: {current_date}",
        volume=show_volume,
        show_nontrading=False,
        returnfig=True
    )

    ax = axes[0]

    # ------------------------------------------------------------
    # 🔥 Vertical separator (start of current day)
    # ------------------------------------------------------------
    
    # Find start of current day in combined
    curr_start_time = curr_df.index.min()
    # Convert to index position
    x_pos = combined.index.get_loc(curr_start_time)
    ax.axvline(x=x_pos, color="black", linestyle="--", linewidth=1)
    #ax.axvline(curr_start_time, color="black", linestyle="--", linewidth=1)

    # ------------------------------------------------------------
    # 🔥 First-hour box
    # ------------------------------------------------------------
    fh_start_time = fh_start
    fh_end_time = fh_end
    x_start = combined.index.get_loc(fh_start_time)
    x_end = combined.index.get_loc(fh_end_time)
    ax.axvspan(
    x_start,
    x_end,
    ymin=0,
    ymax=1,
    alpha=0.2,
    color="blue"
)
    """
    if fh_start is not None:
        ax.axvspan(
            fh_start,
            fh_end,
            ymin=0,
            ymax=1,
            alpha=0.2,
            color="blue"
        )"""

    mpf.show()

 

# Load data
ohlc = pd.read_csv(r"D:\Zerodha\Dhan\Nifty_data.csv")
ohlc = normalize(ohlc)

# Optional params
params = pd.read_csv(r"D:\BreakOutTrading\IntradayTrading\MarketSentiment\rawparameters.csv")

# Call function
"""
plot_day_pair(
    ohlc_df=ohlc,
    current_date=pd.to_datetime("2023-02-03").date(),
    params_df=params
)
"""

import random
import pandas as pd

ohlc["date"] = pd.to_datetime(ohlc["timestamp"]).dt.date

dates = sorted(ohlc["date"].unique())

# Skip first day
dates = dates[1:]

sample_dates = random.sample(list(dates), min(10, len(dates)))

for d in sample_dates:
    plot_day_pair(
        ohlc_df=ohlc,
        current_date=d,
        params_df=params
    )


