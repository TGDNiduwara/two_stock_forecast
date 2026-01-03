# Two-Stock Forecast (JPM & KO)

A production-grade End-to-End Machine Learning pipeline to forecast stock movements using a PyTorch GRU.

## 🏗 Architecture

The system uses a linear ETL -> Inference pipeline:

1.  **Ingest** (`src/ingest`): Playwright scraper for Stooq.com data (Idempotent).
2.  **Process** (`src/data`): Polars for schema enforcement, cleaning, and Parquet storage.
3.  **Features** (`src/features`): Technical indicators (RSI, Volatility, SMAs). **Leakage-free design.**
4.  **Model** (`src/models`):
    * **Baseline**: Logistic Regression.
    * **Production**: PyTorch GRU (30-day lookback sequence model).
5.  **Serve** (`src/dashboard`): Plotly Dash web application.

## 🚀 Quick Start

**Prerequisites**: Python 3.12+, `uv`.

1.  **Run the Daily Job** (Scrape -> Train -> Predict):
    ```bash
    uv run src/jobs/run_daily.py
    ```

2.  **Start the Dashboard**:
    ```bash
    uv run src/dashboard/app.py
    ```
    *Access at: http://localhost:8050*

## 🧪 Testing

Run integrity checks to verify no look-ahead bias:
```bash
uv run pytest