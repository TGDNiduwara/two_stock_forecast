import pytest
import polars as pl
import numpy as np
from pathlib import Path
import sys

# Add src to path so we can import the Dataset class
sys.path.append(str(Path.cwd()))

from src.models.train_gru import StockSequenceDataset

# Load real features for testing
FEATURES_PATH = Path("data/processed/features.parquet")

@pytest.fixture
def df():
    if not FEATURES_PATH.exists():
        pytest.skip("Features file not found. Run pipeline first.")
    return pl.read_parquet(FEATURES_PATH).sort(["ticker", "date"])

def test_label_no_leakage(df):
    """
    Check 1: Ensure label at T depends on T+1 return.
    If label at T == 1 and return at T < 0, we have a bug.
    """
    # Test on JPM
    sub = df.filter(pl.col("ticker") == "JPM")
    
    # Check 5 random rows (excluding last row where next_ret is null)
    indices = np.random.randint(0, len(sub)-2, 5)
    
    for i in indices:
        i = int(i)
        label = sub["label_up_next"][i]
        next_ret = sub["r1"][i+1] # The return of the NEXT day
        
        if next_ret > 0:
            assert label == 1, f"Row {i}: Return {next_ret:.4f} > 0, but label is {label}"
        elif next_ret <= 0:
            assert label == 0, f"Row {i}: Return {next_ret:.4f} <= 0, but label is {label}"

def test_sequence_alignment(df):
    """
    Check 2: Ensure the sequence ending at row T matches the label at row T.
    """
    ds = StockSequenceDataset(df, is_train=True)
    
    # Check the first valid sequence
    # valid_indices stores the index of the LAST row in the sequence
    idx = ds.valid_indices[0] 
    
    # Get the label from the dataset getter
    _, y_tensor = ds[0]
    y_dataset = y_tensor.item()
    
    # Get the label from the dataframe at that index
    y_dataframe = df["label_up_next"][idx]
    
    assert y_dataset == y_dataframe, "Dataset label != Dataframe label. indexing alignment error!"