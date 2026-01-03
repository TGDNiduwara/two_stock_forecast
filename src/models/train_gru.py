from pathlib import Path

import joblib
import polars as pl
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

# --- Configuration ---
INPUT_FILE = Path("data/processed/features.parquet")
OUTPUT_DIR = Path("data/models/gru_v1")
PRED_OUTPUT = Path("data/processed/predictions_gru.parquet")

SEQ_LEN = 30  # Look back 30 days
HIDDEN_DIM = 32  # Small model (prevents overfitting)
BATCH_SIZE = 64
EPOCHS = 10  # Keep it short for testing
LEARNING_RATE = 0.001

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
TARGET = "label_up_next"

# Ensure output directory exists
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --- 1. Dataset Class (The "Window Slider") ---
class StockSequenceDataset(Dataset):
    def __init__(self, df, scaler=None, is_train=False):
        """
        Args:
            df: Polars DataFrame with features
            scaler: Fitted StandardScaler (optional)
            is_train: If True, fits the scaler
        """
        self.df = df

        # Extract matrices
        X_raw = df.select(FEATURES).to_numpy()
        self.y = df.select(TARGET).to_numpy().flatten()
        self.dates = df.select("date").to_series().to_list()
        self.tickers = df.select("ticker").to_series().to_list()

        # Scaling (Critical for Neural Nets)
        if is_train:
            self.scaler = StandardScaler()
            self.X = self.scaler.fit_transform(X_raw)
        else:
            self.scaler = scaler
            self.X = self.scaler.transform(X_raw)

        # Pre-calculate valid indices
        # We need a sequence of SEQ_LEN.
        # So index i is valid if it and the previous SEQ_LEN-1 rows belong to the same ticker.
        # This is a simplified check assuming data is sorted by Ticker, Date.
        # Ideally, we filter indices where ticker[i] == ticker[i - seq_len + 1]

        # Group by ticker to find valid start indices
        # (This is a slightly hacky but fast way for sorted data)
        self.valid_indices = []
        ticker_col = df["ticker"].to_list()

        for i in range(SEQ_LEN - 1, len(df)):
            # Ensure the sequence is entirely within ONE stock (don't mix JPM end with KO start)
            if ticker_col[i] == ticker_col[i - SEQ_LEN + 1]:
                self.valid_indices.append(i)

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        # The 'idx' argument maps to our list of VALID end-points
        end_row = self.valid_indices[idx]
        start_row = end_row - SEQ_LEN + 1

        # Sequence: Rows [start_row ... end_row] (inclusive)
        x_seq = self.X[start_row : end_row + 1]

        # Target: The label at the END of the sequence
        # (Remember: label at T is "returns for T+1", so this is correct)
        y_label = self.y[end_row]

        return torch.tensor(x_seq, dtype=torch.float32), torch.tensor(
            y_label, dtype=torch.float32
        )

    def get_metadata(self, idx):
        # Helper to retrieve Date/Ticker for prediction saving
        end_row = self.valid_indices[idx]
        return self.dates[end_row], self.tickers[end_row]


# --- 2. The Model (Simple GRU) ---
class SimpleGRU(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super(SimpleGRU, self).__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)  # Output: 1 probability logit
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x shape: [Batch, Seq_Len, Features]
        # GRU returns: output, hidden
        _, h_n = self.gru(x)

        # h_n shape: [1, Batch, Hidden] -> We want [Batch, Hidden]
        last_hidden = h_n[-1]

        # Linear layer
        logits = self.fc(last_hidden)
        return logits


# --- 3. Training Loop ---
def train():
    print("--- Starting GRU Training ---")

    # Load Data
    df = pl.read_parquet(INPUT_FILE)
    df = df.drop_nulls(subset=[TARGET] + FEATURES)
    df = df.sort(["ticker", "date"])  # STRICT sort needed for sequence logic

    # Time Split (Reusing logic from baseline)
    dates = df.select("date").unique().sort("date")["date"].to_list()
    train_cutoff = dates[int(len(dates) * 0.70)]
    val_cutoff = dates[int(len(dates) * 0.85)]

    print(f"✂️  Split: Train <= {train_cutoff} < Val <= {val_cutoff} < Test")

    # Create Datasets
    train_df = df.filter(pl.col("date") <= train_cutoff)
    val_df = df.filter((pl.col("date") > train_cutoff) & (pl.col("date") <= val_cutoff))
    test_df = df.filter(pl.col("date") > val_cutoff)

    # Initialize Train DS (fits scaler)
    train_ds = StockSequenceDataset(train_df, is_train=True)
    scaler = train_ds.scaler

    # Initialize Val/Test DS (uses trained scaler)
    val_ds = StockSequenceDataset(val_df, scaler=scaler, is_train=False)
    test_ds = StockSequenceDataset(test_df, scaler=scaler, is_train=False)

    # DataLoaders
    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True
    )  # Shuffle OK here (sequences are self-contained)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    print(f"📚 Samples: Train={len(train_ds)}, Val={len(val_ds)}")

    # Model Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Device: {device}")

    model = SimpleGRU(input_dim=len(FEATURES), hidden_dim=HIDDEN_DIM).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Training Loop
    best_val_auc = 0

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0

        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)

            optimizer.zero_grad()
            outputs = model(X_batch).squeeze()  # [Batch, 1] -> [Batch]
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        # Validation Step
        model.eval()
        val_preds = []
        val_targets = []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(device)
                outputs = model(X_batch).squeeze()
                probs = torch.sigmoid(outputs)
                val_preds.extend(probs.cpu().numpy())
                val_targets.extend(y_batch.numpy())

        val_auc = roc_auc_score(val_targets, val_preds)
        print(
            f"Epoch {epoch + 1}/{EPOCHS} | Loss: {train_loss / len(train_loader):.4f} | Val AUC: {val_auc:.4f}"
        )

        # Save Best
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save(model.state_dict(), OUTPUT_DIR / "gru_best.pt")
            joblib.dump(scaler, OUTPUT_DIR / "scaler.pkl")

    # --- 4. Final Evaluation & Saving Predictions ---
    print("\n--- Generating Predictions ---")
    model.load_state_dict(torch.load(OUTPUT_DIR / "gru_best.pt"))
    model.eval()

    # We want predictions for ALL splits to compare in dashboard
    # Helper to predict on a dataset and return a DataFrame
    def predict_dataset(dataset, split_name):
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
        all_probs = []

        with torch.no_grad():
            for X_batch, _ in loader:
                X_batch = X_batch.to(device)
                outputs = model(X_batch).squeeze()
                probs = torch.sigmoid(outputs)
                all_probs.extend(probs.cpu().numpy())

        # Reconstruct DataFrame
        # We must use dataset.valid_indices to match rows
        dates = []
        tickers = []
        targets = []

        for idx in range(len(dataset)):
            d, t = dataset.get_metadata(idx)
            # Need actual target for verification
            targets.append(dataset.y[dataset.valid_indices[idx]])
            dates.append(d)
            tickers.append(t)

        return pl.DataFrame(
            {
                "asof_date": dates,
                "ticker": tickers,
                "actual_label": targets,
                "proba_up": all_probs,
                "split_group": split_name,
                "model_version": "gru_v1",
            }
        )

    p1 = predict_dataset(train_ds, "train")
    p2 = predict_dataset(val_ds, "val")
    p3 = predict_dataset(test_ds, "test")

    full_preds = pl.concat([p1, p2, p3])
    full_preds.write_parquet(PRED_OUTPUT)
    print(f"✅ Predictions saved to {PRED_OUTPUT}")


if __name__ == "__main__":
    train()
