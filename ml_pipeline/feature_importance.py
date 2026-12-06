"""
Feature selection and permutation feature importance estimation.
Strictly uses training and validation sets only (no test set leakage).
"""

from __future__ import annotations

from typing import List, Dict, Any, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance


def compute_and_select_features(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    top_k: int = 40,
    random_state: int = 42,
    n_repeats: int = 5,
) -> Tuple[List[str], np.ndarray, List[Dict[str, Any]]]:
    """
    Fit Random Forest on X_train, compute permutation importance on X_val,
    select top_k features, and normalize their non-negative importances to sum to 1.

    Returns
    -------
    selected_features : list of top_k feature names
    normalized_importances : np.ndarray of shape (top_k,) summing to 1.0
    ranking_records : list of dicts with permutation & impurity importance for all top_k features
    """
    rf = RandomForestClassifier(
        n_estimators=150,
        random_state=random_state,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )
    rf.fit(X_train, y_train)

    perm = permutation_importance(
        rf,
        X_val,
        y_val,
        n_repeats=n_repeats,
        random_state=random_state,
        scoring="f1",
        n_jobs=-1,
    )

    perm_mean = np.maximum(perm.importances_mean, 0.0)
    perm_std = perm.importances_std
    impurity_imp = rf.feature_importances_

    feature_names = list(X_train.columns)
    order = np.argsort(perm_mean)[::-1][:top_k]

    selected_features = [feature_names[i] for i in order]
    selected_perm = perm_mean[order]

    total_imp = float(np.sum(selected_perm))
    if total_imp <= 0:
        normalized_importances = np.full(top_k, 1.0 / top_k, dtype=np.float64)
    else:
        normalized_importances = selected_perm / total_imp

    ranking_records: List[Dict[str, Any]] = []
    for rank, idx in enumerate(order, start=1):
        ranking_records.append(
            {
                "rank": rank,
                "feature": feature_names[idx],
                "permutation_importance": float(perm_mean[idx]),
                "permutation_std": float(perm_std[idx]),
                "normalized_importance": float(normalized_importances[rank - 1]),
                "impurity_importance": float(impurity_imp[idx]),
            }
        )

    return selected_features, normalized_importances, ranking_records
