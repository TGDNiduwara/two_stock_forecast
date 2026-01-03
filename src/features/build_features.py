from pathlib import Path

import plotly.express as px
import polars as pl

# --- Configuration ---
INPUT_FILE = Path("data/processed/ohlcv.parquet")
OUTPUT_FILE = Path("data/processed/features.parquet")
PLOT_FILE = Path("data/processed/feature_debug.html")


def calculate_features(df: pl.DataFrame) -> pl.DataFrame:
    """
    Generates technical indicators and the target label.
    """
    # 1. Sort is critical for time-series operations
    df = df.sort(["ticker", "date"])

    # 2. Define Window Sizes
    windows = [10, 20, 50]

    # 3. Base Calculations (Log Returns)
    # r1 = ln(Price_t / Price_t-1)
    df = df.with_columns(
        [(pl.col("close").log() - pl.col("close").shift(1).log()).alias("r1")]
    )

    # 4. Rolling Features (Grouped by Ticker)
    # We use .over("ticker") to ensure calculations don't bleed from JPM into KO
    ops = []

    # -- Lagged Returns (r5, r20) --
    for w in [5, 20]:
        ops.append(
            pl.col("r1").rolling_sum(window_size=w).over("ticker").alias(f"r{w}")
        )

    # -- Volatility (Std Dev of Returns) --
    for w in [10, 20]:
        ops.append(
            pl.col("r1").rolling_std(window_size=w).over("ticker").alias(f"vol{w}")
        )

    # -- Moving Averages (SMA) & Ratios --
    for w in windows:
        sma_col = f"sma{w}"
        ops.append(
            pl.col("close").rolling_mean(window_size=w).over("ticker").alias(sma_col)
        )

    df = df.with_columns(ops)

    # 5. Ratio Features (Now that SMAs exist)
    ratio_ops = [
        (pl.col("close") / pl.col("sma20")).alias("ratio_sma20"),
        (pl.col("close") / pl.col("sma50")).alias("ratio_sma50"),
        ((pl.col("high") - pl.col("low")) / pl.col("close")).alias("norm_range"),
    ]

    # -- Volume Z-Score --
    # (Vol - Mean) / Std
    vol_mean = pl.col("volume").rolling_mean(20).over("ticker")
    vol_std = pl.col("volume").rolling_std(20).over("ticker")
    ratio_ops.append(((pl.col("volume") - vol_mean) / vol_std).alias("volume_z20"))

    df = df.with_columns(ratio_ops)

    return df


def add_target(df: pl.DataFrame) -> pl.DataFrame:
    """
    Creates the label: Did the price go UP the next day?
    1 = Up, 0 = Down/Flat
    """
    # We look 1 step into the future (-1)
    next_return = pl.col("r1").shift(-1).over("ticker")

    return df.with_columns([(next_return > 0).cast(pl.Int8).alias("label_up_next")])


def main():
    print("--- Starting Feature Engineering ---")

    if not INPUT_FILE.exists():
        print(f"❌ Input file not found: {INPUT_FILE}")
        return

    # 1. Load Data
    df = pl.read_parquet(INPUT_FILE)
    print(f"Loaded {len(df)} rows.")

    # 2. Generate Features
    df = calculate_features(df)

    # 3. Add Target Label
    df = add_target(df)

    # 4. Clean Up (Drop rows with NaNs from rolling windows)
    # The first 50 rows will have NaNs because of SMA50
    # The LAST row will have NaN label because there is no "next day"
    df_clean = df.drop_nulls()

    dropped = len(df) - len(df_clean)
    print(f"Dropped {dropped} rows (warm-up period + last row).")
    print(f"Final dataset: {len(df_clean)} rows.")

    # 5. Save
    df_clean.write_parquet(OUTPUT_FILE)
    print(f"✅ Features saved to {OUTPUT_FILE}")

    # 6. Sanity Check Plot (Visualizing "Leakage Guard")
    print("\n--- Generating Sanity Check Plot ---")

    # Take a small slice of JPM
    plot_df = df_clean.filter(pl.col("ticker") == "JPM").tail(100)

    fig = px.line(
        plot_df,
        x="date",
        y=["close", "sma20", "sma50"],
        title="JPM Close vs SMAs (Sanity Check)",
    )

    # Add volume Z-score as a bar chart on secondary axis concept (simplified here)
    fig.write_html(PLOT_FILE)
    print(f"📊 Plot saved to {PLOT_FILE}. Open this to verify SMAs trail price!")

    # 7. Leakage Test (Manual Print)
    print("\n--- Leakage Test (Last 3 rows of JPM) ---")
    # We want to see that the label for Today matches the return of Tomorrow
    test_cols = ["date", "close", "r1", "label_up_next"]
    print(df.filter(pl.col("ticker") == "JPM").select(test_cols).tail(3))


if __name__ == "__main__":
    main()
