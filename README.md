# Market Sentiment Pipeline

This project converts an OHLC CSV into:

- `outputs/raw_parameters/rawparameters.csv`
- `outputs/sentiment/market_sentiment_output.csv`
- `outputs/evaluation/evaluation_report.txt`

## Run

```bash
python run_pipeline.py path/to/your.csv --output-dir outputs

