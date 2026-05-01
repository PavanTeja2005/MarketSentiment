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
