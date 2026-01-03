from pathlib import Path

import plotly.graph_objects as go
import polars as pl

# --- Configuration ---
PREDS_FILE = Path("../../data/processed/predictions_baseline.parquet")
OHLCV_FILE = Path("../../data/processed/ohlcv.parquet")
OUTPUT_HTML = Path("../../data/processed/backtest_results.html")

COST_BPS = 0.0010  # 10 basis points (0.10%) per trade
PROB_THRESHOLD = 0.55


def load_and_merge_data():
    """
    Joins predictions (as of T) with the ACTUAL return of T+1.
    """
    # 1. Load Prices & Calculate Next Day Return
    # We trade at Close of Day T. We realize return of Day T+1.
    ohlcv = pl.read_parquet(OHLCV_FILE).sort(["ticker", "date"])

    # Calculate simple percent change for the NEXT day
    ohlcv = ohlcv.with_columns(
        [pl.col("close").pct_change().shift(-1).over("ticker").alias("next_ret")]
    )

    # 2. Load Predictions
    preds = pl.read_parquet(PREDS_FILE)

    # 3. Join
    # preds.asof_date is "Day T". ohlcv.date is "Day T".
    # We want 'next_ret' from that row (which is the return of T+1).
    df = preds.join(
        ohlcv.select(["date", "ticker", "next_ret"]),
        left_on=["asof_date", "ticker"],
        right_on=["date", "ticker"],
        how="inner",
    )

    return df


def run_strategy(df: pl.DataFrame):
    """
    Applies the trading rule and calculates equity curves.
    """
    # 1. Define Signal
    # If prob > 0.55, signal = 1 (Long). Else 0 (Cash).
    df = df.with_columns(
        [
            pl.when(pl.col("proba_up") > PROB_THRESHOLD)
            .then(pl.lit(1))
            .otherwise(pl.lit(0))
            .alias("signal")
        ]
    )

    # 2. Calculate Costs
    # We pay transaction costs only when we CHANGE position.
    # diff(signal) != 0 implies a trade occurred.
    # Note: ABS(diff) because buying (0->1) and selling (1->0) both cost money.
    df = df.with_columns(
        [
            (pl.col("signal").diff().abs().fill_null(1) * COST_BPS)
            .over("ticker")
            .alias("cost")
        ]
    )

    # 3. Calculate Strategy Return
    # Return = (Signal * Market_Return) - Cost
    df = df.with_columns(
        [(pl.col("signal") * pl.col("next_ret") - pl.col("cost")).alias("strat_ret")]
    )

    # 4. Cumulative Returns (Equity Curve)
    # 1 + cum_sum(log_ret) is approximation, but cum_prod(1+pct) is exact.
    # We use cum_prod for accuracy.
    df = df.with_columns(
        [
            (1 + pl.col("strat_ret")).cum_prod().over("ticker").alias("equity_curve"),
            (1 + pl.col("next_ret")).cum_prod().over("ticker").alias("buy_hold_curve"),
        ]
    )

    return df


def plot_results(df: pl.DataFrame):
    """
    Generates an interactive Plotly dashboard.
    """
    fig = go.Figure()

    tickers = df["ticker"].unique().to_list()

    for ticker in tickers:
        t_df = df.filter(pl.col("ticker") == ticker)

        # Buy & Hold (Dashed)
        fig.add_trace(
            go.Scatter(
                x=t_df["asof_date"],
                y=t_df["buy_hold_curve"],
                mode="lines",
                line=dict(dash="dash", width=1),
                name=f"{ticker} Buy & Hold",
                opacity=0.6,
            )
        )

        # Strategy (Solid)
        fig.add_trace(
            go.Scatter(
                x=t_df["asof_date"],
                y=t_df["equity_curve"],
                mode="lines",
                line=dict(width=2),
                name=f"{ticker} Strategy (Thresh {PROB_THRESHOLD})",
            )
        )

    # Add background color for Test Set
    test_start = df.filter(pl.col("split_group") == "test")["asof_date"].min()

    if test_start:
        # FIX: Draw the line WITHOUT text to avoid the math error
        fig.add_vline(x=test_start, line_width=1, line_dash="dot")

        # Add the text manually using the proper annotation function
        fig.add_annotation(
            x=test_start,
            y=1.05,  # 5% above the top of the chart
            yref="paper",  # Use chart coordinates for Y
            text="Test Set Start",
            showarrow=False,
            align="left",
        )

    fig.update_layout(
        title=f"Backtest: Logistic Regression Baseline (Threshold > {PROB_THRESHOLD})",
        yaxis_title="Growth of $1",
        template="plotly_dark",
        height=600,
    )

    # Save
    fig.write_html(OUTPUT_HTML)
    print(f"📊 Backtest plot saved to {OUTPUT_HTML}")


def main():
    print("--- Starting Backtest ---")

    # 1. Prepare
    df = load_and_merge_data()
    print(f"Loaded {len(df)} rows of predictions/returns.")

    # 2. Simulate
    res = run_strategy(df)

    # 3. Calculate Summary Stats (Test Set Only)
    test_res = res.filter(pl.col("split_group") == "test")
    avg_ret = test_res["strat_ret"].mean() * 252  # Annualized
    print("\n--- Test Set Performance ---")
    print(f"Annualized Return: {avg_ret:.2%}")
    print(f"Total Trades: {test_res['cost'].sum() / COST_BPS:.0f}")

    # 4. Visualize
    plot_results(res)


if __name__ == "__main__":
    main()
