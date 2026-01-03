from pathlib import Path

import dash
import plotly.express as px
import plotly.graph_objects as go
import polars as pl
from dash import Input, Output, callback, dcc, html
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve

# --- Configuration ---
DATA_DIR = Path("../../data/processed")
PRED_BASELINE = DATA_DIR / "predictions_baseline.parquet"
PRED_GRU = DATA_DIR / "predictions_gru.parquet"  # Will load if exists
OHLCV_FILE = DATA_DIR / "ohlcv.parquet"


# --- 1. Load Data (Cached) ---
def load_data():
    """Loads and combines all available model predictions."""
    print("Loading data...")

    # Load Prices
    ohlcv = pl.read_parquet(OHLCV_FILE).sort(["ticker", "date"])

    # Load Baseline
    df_base = pl.read_parquet(PRED_BASELINE)

    # Load GRU (if it exists yet)
    if PRED_GRU.exists():
        df_gru = pl.read_parquet(PRED_GRU)
        # Combine
        combined = pl.concat([df_base, df_gru])
    else:
        combined = df_base

    # Join with OHLCV to get Open/High/Low (for candlestick charts)
    # We join on Ticker + Date
    full_df = combined.join(
        ohlcv, left_on=["ticker", "asof_date"], right_on=["ticker", "date"], how="inner"
    )

    # Calculate Next Day Return (for equity curves)
    full_df = full_df.sort(["ticker", "asof_date"])
    full_df = full_df.with_columns(
        [pl.col("close").pct_change().shift(-1).over("ticker").alias("next_ret")]
    )

    return full_df.to_pandas()  # Dash works best with Pandas


# Load once on startup
df = load_data()
available_models = df["model_version"].unique().tolist()
available_tickers = df["ticker"].unique().tolist()

# --- 2. Initialize App ---
app = dash.Dash(__name__, title="Two-Stock Forecast", suppress_callback_exceptions=True)

# --- 3. Layout ---
app.layout = html.Div(
    [
        html.H1("🚀 Two-Stock Forecast Dashboard", style={"textAlign": "center"}),
        # Global Controls
        html.Div(
            [
                html.Label("Select Model:"),
                dcc.Dropdown(
                    id="model-select",
                    options=available_models,
                    value=available_models[0],
                    clearable=False,
                    style={"width": "200px"},
                ),
                html.Label("Select Ticker:", style={"marginLeft": "20px"}),
                dcc.Dropdown(
                    id="ticker-select",
                    options=available_tickers,
                    value=available_tickers[0],
                    clearable=False,
                    style={"width": "150px"},
                ),
            ],
            style={"display": "flex", "padding": "20px", "backgroundColor": "#f0f0f0"},
        ),
        # Tabs
        dcc.Tabs(
            [
                dcc.Tab(
                    label="📈 Overview & Backtest",
                    children=[
                        html.Div(
                            [
                                html.H3("Equity Curve (Test Set)"),
                                dcc.Graph(id="equity-curve"),
                                html.Div(
                                    id="metrics-card",
                                    style={"padding": "20px", "fontSize": "18px"},
                                ),
                            ],
                            style={"padding": "20px"},
                        )
                    ],
                ),
                dcc.Tab(
                    label="🔍 Ticker Detail",
                    children=[
                        html.Div(
                            [
                                html.H3("Price vs Predictions"),
                                dcc.Graph(id="candlestick-chart"),
                                html.H3("Model Confidence (Probability Up)"),
                                dcc.Graph(id="prob-chart"),
                            ],
                            style={"padding": "20px"},
                        )
                    ],
                ),
                dcc.Tab(
                    label="🧮 Diagnostics",
                    children=[
                        html.Div(
                            [
                                html.Div(
                                    [html.H4("ROC Curve"), dcc.Graph(id="roc-curve")],
                                    style={"width": "48%", "display": "inline-block"},
                                ),
                                html.Div(
                                    [
                                        html.H4("Confusion Matrix (Threshold 0.55)"),
                                        dcc.Graph(id="conf-matrix"),
                                    ],
                                    style={"width": "48%", "display": "inline-block"},
                                ),
                            ],
                            style={"padding": "20px"},
                        )
                    ],
                ),
            ]
        ),
    ]
)

# --- 4. Callbacks (Interactivity) ---


@callback(
    [Output("equity-curve", "figure"), Output("metrics-card", "children")],
    [Input("model-select", "value"), Input("ticker-select", "value")],
)
def update_overview(model, ticker):
    # Filter Data (Test Set Only for Backtest)
    mask = (
        (df["model_version"] == model)
        & (df["ticker"] == ticker)
        & (df["split_group"] == "test")
    )
    sub_df = df[mask].copy()

    if sub_df.empty:
        return go.Figure(), "No data for this selection."

    # Backtest Logic (Simple)
    threshold = 0.55
    sub_df["signal"] = (sub_df["proba_up"] > threshold).astype(int)
    sub_df["strat_ret"] = sub_df["signal"] * sub_df["next_ret"]

    # Cumulative Return
    sub_df["Equity Strategy"] = (1 + sub_df["strat_ret"]).cumprod()
    sub_df["Buy & Hold"] = (1 + sub_df["next_ret"]).cumprod()

    # Plot
    fig = px.line(
        sub_df,
        x="asof_date",
        y=["Equity Strategy", "Buy & Hold"],
        title=f"Strategy Performance: {ticker} (Test Set)",
    )

    # Metrics
    total_ret = sub_df["Equity Strategy"].iloc[-1] - 1
    acc = accuracy_score(sub_df["actual_label"], sub_df["signal"])
    metrics = f"Model: {model} | Ticker: {ticker} | Total Return: {total_ret:.2%} | Directional Accuracy: {acc:.2%}"

    return fig, metrics


@callback(
    [Output("candlestick-chart", "figure"), Output("prob-chart", "figure")],
    [Input("model-select", "value"), Input("ticker-select", "value")],
)
def update_detail(model, ticker):
    # Show last 100 days of TEST set for clarity
    mask = (
        (df["model_version"] == model)
        & (df["ticker"] == ticker)
        & (df["split_group"] == "test")
    )
    sub_df = df[mask].tail(100).copy()

    # Candlestick
    fig_candle = go.Figure(
        data=[
            go.Candlestick(
                x=sub_df["asof_date"],
                open=sub_df["open"],
                high=sub_df["high"],
                low=sub_df["low"],
                close=sub_df["close"],
                name="Price",
            )
        ]
    )
    # Add Buy Signals
    buys = sub_df[sub_df["proba_up"] > 0.55]
    fig_candle.add_trace(
        go.Scatter(
            x=buys["asof_date"],
            y=buys["low"] * 0.99,
            mode="markers",
            marker_symbol="triangle-up",
            marker_color="green",
            marker_size=10,
            name="Buy Signal",
        )
    )

    # Probability Chart
    fig_prob = px.line(
        sub_df, x="asof_date", y="proba_up", title="Model Probability (Up)"
    )
    fig_prob.add_hline(
        y=0.55, line_dash="dash", line_color="red", annotation_text="Threshold"
    )

    return fig_candle, fig_prob


@callback(
    [Output("roc-curve", "figure"), Output("conf-matrix", "figure")],
    [Input("model-select", "value")],
)
def update_diagnostics(model):
    # Diagnostics use ALL test data (combined tickers)
    mask = (df["model_version"] == model) & (df["split_group"] == "test")
    sub_df = df[mask].dropna(subset=["actual_label"])

    if sub_df.empty:
        return go.Figure(), go.Figure()

    # ROC
    fpr, tpr, _ = roc_curve(sub_df["actual_label"], sub_df["proba_up"])

    fig_roc = go.Figure()
    fig_roc.add_trace(
        go.Scatter(
            x=fpr,
            y=tpr,
            fill="tozeroy",  # This creates the "Area" effect
            mode="lines",
            name="Model",
        )
    )
    fig_roc.add_shape(type="line", line=dict(dash="dash"), x0=0, x1=1, y0=0, y1=1)
    fig_roc.update_layout(
        title="ROC Curve",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
    )

    # Confusion Matrix
    preds = (sub_df["proba_up"] > 0.55).astype(int)
    cm = confusion_matrix(sub_df["actual_label"], preds)
    fig_cm = px.imshow(
        cm,
        text_auto=True,
        title="Confusion Matrix",
        labels=dict(x="Predicted", y="Actual"),
        x=["Down/Flat", "Up"],
        y=["Down/Flat", "Up"],
    )

    return fig_roc, fig_cm


if __name__ == "__main__":
    # Debug=True allows hot-reloading (changes appear instantly)
    app.run(debug=True, host="0.0.0.0", port=8050)
