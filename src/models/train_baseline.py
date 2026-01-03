from pathlib import Path

import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

# --- Configuration ---
INPUT_FILE = Path("../../data/processed/features.parquet")
OUTPUT_FILE = Path("../../data/processed/predictions_baseline.parquet")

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


def get_time_split_dates(df: pl.DataFrame):
    """
    Calculates the cutoff dates for a 70/15/15 split.
    Does NOT shuffle.
    """
    # Get unique sorted dates
    dates = df.select("date").unique().sort("date")["date"].to_list()
    n = len(dates)

    # Indices for splits
    train_end_idx = int(n * 0.70)
    val_end_idx = int(n * 0.85)

    train_cutoff = dates[train_end_idx]
    val_cutoff = dates[val_end_idx]

    print("📅 Split Dates:")
    print(f"   Train End: {train_cutoff}")
    print(f"   Val End:   {val_cutoff}")

    return train_cutoff, val_cutoff


def train_and_evaluate():
    print("--- Starting Baseline Training (Logistic Regression) ---")

    # 1. Load Data
    df = pl.read_parquet(INPUT_FILE)

    # Drop the last row (where label is null)
    df = df.drop_nulls(subset=[TARGET] + FEATURES)

    # 2. Time Split
    train_cutoff, val_cutoff = get_time_split_dates(df)

    # Create masks using the cutoff dates
    # Train: Date <= Train End
    train_data = df.filter(pl.col("date") <= train_cutoff)

    # Val: Train End < Date <= Val End
    val_data = df.filter(
        (pl.col("date") > train_cutoff) & (pl.col("date") <= val_cutoff)
    )

    # Test: Date > Val End
    test_data = df.filter(pl.col("date") > val_cutoff)

    print(
        f"📊 Dataset Shapes: Train={len(train_data)}, Val={len(val_data)}, Test={len(test_data)}"
    )

    # 3. Prepare Sklearn Arrays
    X_train = train_data.select(FEATURES).to_numpy()
    y_train = train_data.select(TARGET).to_numpy().ravel()

# Validation Set
    X_val = val_data.select(FEATURES).to_numpy()
    y_val = val_data.select(TARGET).to_numpy().ravel()

    # Test Set
    X_test = test_data.select(FEATURES).to_numpy()
    y_test = test_data.select(TARGET).to_numpy().ravel()

    # 4. Train Model
    model = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
    model.fit(X_train, y_train)

    # --- FIX: Log Validation Score ---
    val_acc = model.score(X_val, y_val)
    print(f"   Train Acc: {model.score(X_train, y_train):.4f} | Val Acc: {val_acc:.4f}")

    # 5. Evaluate (on Test Set)
    print("\n--- Test Set Metrics ---")
    # Get probabilities (for class 1)
    probs_test = model.predict_proba(X_test)[:, 1]
    preds_test = model.predict(X_test)

    acc = accuracy_score(y_test, preds_test)
    roc = roc_auc_score(y_test, probs_test)
    prec = precision_score(y_test, preds_test)
    rec = recall_score(y_test, preds_test)
    brier = brier_score_loss(y_test, probs_test)

    print(f"   Accuracy:  {acc:.4f}")
    print(f"   ROC-AUC:   {roc:.4f} (0.50 is random guessing)")
    print(f"   Precision: {prec:.4f}")
    print(f"   Recall:    {rec:.4f}")
    print(f"   Brier:     {brier:.4f} (Lower is better)")

    # 6. Save Predictions (for all splits, useful for analysis)
    # We will re-predict on the full dataset to store everything in one file
    full_X = df.select(FEATURES).to_numpy()
    full_probs = model.predict_proba(full_X)[:, 1]
    full_preds = model.predict(full_X)

    # Create Output DataFrame
    output_df = df.select(["date", "ticker", TARGET]).rename({TARGET: "actual_label"})
    output_df = output_df.with_columns(
        [
            pl.Series(name="proba_up", values=full_probs),
            pl.Series(name="pred_class", values=full_preds),
            pl.lit("baseline_logreg").alias("model_version"),
            # Add a split column so we know which row belonged to which set
            pl.when(pl.col("date") <= train_cutoff)
            .then(pl.lit("train"))
            .when(pl.col("date") <= val_cutoff)
            .then(pl.lit("val"))
            .otherwise(pl.lit("test"))
            .alias("split_group"),
        ]
    )

    output_df = output_df.rename({"date": "asof_date"})

    output_df.write_parquet(OUTPUT_FILE)
    print(f"\n✅ Predictions saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    train_and_evaluate()
