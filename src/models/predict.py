from pathlib import Path

import joblib
import numpy as np
import polars as pl
import torch
import torch.nn as nn

# --- Configuration ---
# Must match training config exactly
FEATURES = [
    "r1",
    "r5",
    "r20",
    "vol10",
    "vol20",
    "sma10",
    "sma20",
    "sma50",
    "ratio_sma20",
    "ratio_sma50",
    "norm_range",
    "volume_z20",
]
SEQ_LEN = 30
HIDDEN_DIM = 32
MODEL_PATH = Path("data/models/gru_v1/gru_best.pt")
SCALER_PATH = Path("data/models/gru_v1/scaler.pkl")
INPUT_FILE = Path("data/processed/features.parquet")
OUTPUT_FILE = Path("data/processed/predictions_gru.parquet")


# --- Model Architecture (Must be identical to training) ---
class SimpleGRU(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super(SimpleGRU, self).__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        _, h_n = self.gru(x)
        last_hidden = h_n[-1]
        logits = self.fc(last_hidden)
        return logits


def predict():
    print("--- Starting Daily Inference ---")

    # 1. Load Resources
    if not MODEL_PATH.exists() or not SCALER_PATH.exists():
        print("❌ Model or Scaler not found! Run train_gru.py first.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SimpleGRU(input_dim=len(FEATURES), hidden_dim=HIDDEN_DIM).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    scaler = joblib.load(SCALER_PATH)

    # 2. Load Data
    df = pl.read_parquet(INPUT_FILE).sort(["ticker", "date"])

    # 3. Prepare Sequences
    # We will predict for EVERY valid day to keep the file consistent.
    # (In a huge production system, you'd only do the new rows, but this is safer).

    # Group by ticker to handle sequences correctly
    tickers = df["ticker"].unique().to_list()
    all_preds = []

    print(f"Generating predictions for {len(tickers)} tickers...")

    for ticker in tickers:
        t_df = df.filter(pl.col("ticker") == ticker)

        # We need at least SEQ_LEN rows to make 1 prediction
        if len(t_df) < SEQ_LEN:
            continue

        # Prepare Data Matrix
        X_raw = t_df.select(FEATURES).to_numpy()
        X_scaled = scaler.transform(X_raw)

        # Create Sliding Windows (Fast List Comprehension)
        # We want to predict for index i, using data from i-SEQ_LEN+1 to i
        sequences = []
        valid_indices = []

        # Start from index SEQ_LEN-1
        for i in range(SEQ_LEN - 1, len(t_df)):
            seq = X_scaled[i - SEQ_LEN + 1 : i + 1]
            sequences.append(seq)
            valid_indices.append(i)

        if not sequences:
            continue

        # Convert to Tensor
        X_tensor = torch.tensor(np.array(sequences), dtype=torch.float32).to(device)

        # Inference
        with torch.no_grad():
            logits = model(X_tensor).squeeze()
            probs = torch.sigmoid(logits).cpu().numpy()

        # Handle single prediction edge case (scalar vs array)
        if np.ndim(probs) == 0:
            probs = [probs.item()]

        # Store Results
        # Map back to dates
        dates = t_df[valid_indices]["date"]

        pred_df = pl.DataFrame(
            {
                "asof_date": dates,
                "ticker": [ticker] * len(dates),
                "proba_up": probs,
                "model_version": "gru_v1",
                "split_group": "inference",  # Mark these as inference
            }
        )

        all_preds.append(pred_df)

    # 4. Save
    if all_preds:
        final_df = pl.concat(all_preds)
        final_df.write_parquet(OUTPUT_FILE)
        print(f"✅ Saved {len(final_df)} predictions to {OUTPUT_FILE}")

        # Print latest prediction for fun
        print("\n--- Latest Forecasts ---")
        print(
            final_df.group_by("ticker")
            .last()
            .select(["asof_date", "ticker", "proba_up"])
        )
    else:
        print("⚠️ No predictions generated (not enough data?)")


if __name__ == "__main__":
    predict()
