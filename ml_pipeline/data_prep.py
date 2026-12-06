"""
Data preparation and leakage-free splitting for the Drebin-215 dataset.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple, Dict, Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


DEFAULT_DATASET_PATH = (
    Path(__file__).resolve().parent.parent / "dataset" / "drebin-215-dataset-5560malware-9476-benign.csv"
)


def load_and_clean_drebin(csv_path: str | Path = DEFAULT_DATASET_PATH) -> Tuple[pd.DataFrame, pd.Series, Dict[str, Any]]:
    """
    Load Drebin-215 CSV, clean invalid/missing values, deduplicate, and encode labels.

    Returns
    -------
    X : pd.DataFrame of int8 binary features
    y : pd.Series of int8 labels (1 = MALWARE, 0 = BENIGN)
    stats : dict with dataset composition and cleaning statistics
    """
    df_raw = pd.read_csv(csv_path, low_memory=False)
    n_raw = len(df_raw)

    if "class" not in df_raw.columns:
        raise ValueError("Expected 'class' column in Drebin CSV.")

    # Map labels: 'S' -> 1 (Malware), 'B' -> 0 (Benign)
    y_raw = df_raw["class"].astype(str).str.strip().map({"S": 1, "B": 0})
    X_raw = df_raw.drop(columns=["class"]).apply(pd.to_numeric, errors="coerce")

    valid_mask = y_raw.notna() & X_raw.notna().all(axis=1)
    n_invalid = int((~valid_mask).sum())

    X_clean = X_raw.loc[valid_mask].astype(np.int8)
    y_clean = y_raw.loc[valid_mask].astype(np.int8)

    # Ensure strictly binary {0, 1}
    X_clean = (X_clean > 0).astype(np.int8)

    # Remove exact duplicate feature+label rows to prevent train/test leakage
    combined = X_clean.copy()
    combined["__label__"] = y_clean
    n_before_dedup = len(combined)
    combined = combined.drop_duplicates().reset_index(drop=True)
    n_duplicates_removed = n_before_dedup - len(combined)

    y_final = combined["__label__"].astype(np.int8)
    X_final = combined.drop(columns=["__label__"]).astype(np.int8)

    n_malware = int((y_final == 1).sum())
    n_benign = int((y_final == 0).sum())

    stats = {
        "raw_rows": n_raw,
        "invalid_rows_removed": n_invalid,
        "duplicates_removed": n_duplicates_removed,
        "clean_rows": len(X_final),
        "n_features_raw": X_final.shape[1],
        "n_malware": n_malware,
        "n_benign": n_benign,
        "malware_ratio": round(n_malware / len(X_final), 4),
    }
    return X_final, y_final, stats


def split_dataset(
    X: pd.DataFrame,
    y: pd.Series,
    random_state: int = 42,
    test_size: float = 0.2,
    val_size: float = 0.2,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """
    Stratified split into train (60%), validation (20%), and test (20%).
    """
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    val_rel = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=val_rel, stratify=y_trainval, random_state=random_state
    )
    return X_train, X_val, X_test, y_train, y_val, y_test
