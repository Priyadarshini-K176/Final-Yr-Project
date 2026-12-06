"""
Reproducible experimental pipeline for:
"Importance-Guided Privacy Allocation for Android Malware Detection Using Local Differential Privacy"

Models (with anti-overfitting regularization & validation-set threshold calibration):
- Random Forest (depth-limited, min_samples_leaf=10, balanced class weights)
- XGBoost (depth=4, L1/L2 regularization, subsample=0.8, scale_pos_weight)
- ANN / MLPClassifier (2-layer regularized neural net, early_stopping=True, balanced training)

Zero test leakage:
- Feature selection & permutation importance use train + val only.
- Decision threshold tau is tuned on LDP-randomized validation set only.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, Any, List, Tuple

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml_pipeline.data_prep import load_and_clean_drebin, split_dataset
from ml_pipeline.feature_importance import compute_and_select_features
from privacy.ldp import allocate_budget, randomized_response, verify_composition


EPSILONS = [1.0, 2.0, 4.0, 8.0, 16.0]
STRATEGIES = ["uniform", "importance", "inverse"]
SEEDS = [42, 43, 44]
TOP_K = 40
CLASSIFIER_NAMES = ["XGBoost", "RandomForest", "ANN"]


def _oversample_minority(X: np.ndarray, y: np.ndarray, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Balance training set ONLY via random oversampling of minority class so ANN
    (which lacks a class_weight parameter) does not collapse to majority BENIGN.
    """
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        return X, y
    extra_pos = rng.choice(pos_idx, size=len(neg_idx) - len(pos_idx), replace=True)
    all_idx = np.concatenate([neg_idx, pos_idx, extra_pos])
    rng.shuffle(all_idx)
    return X[all_idx], y[all_idx]


def _build_classifiers(seed: int, scale_pos_weight: float) -> Dict[str, Any]:
    return {
        "XGBoost": XGBClassifier(
            n_estimators=180,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            reg_alpha=1.0,
            min_child_weight=5,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=seed,
            n_jobs=-1,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=10,
            min_samples_split=20,
            max_features="sqrt",
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        ),
        "ANN": MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            alpha=1.0,  # Strong L2 weight decay to prevent overfitting LDP noise
            learning_rate_init=0.001,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=12,
            max_iter=250,
            random_state=seed,
        ),
    }


def _tune_threshold(y_val: np.ndarray, y_val_prob: np.ndarray) -> float:
    """
    Tune binary classification threshold on validation set ONLY to maximize F1
    without degenerating to predicting all-positive or all-negative.
    """
    best_thr = 0.5
    best_f1 = -1.0
    for thr in np.linspace(0.20, 0.80, 25):
        preds = (y_val_prob >= thr).astype(np.int8)
        pos_rate = float(np.mean(preds))
        if pos_rate <= 0.01 or pos_rate >= 0.99:
            continue
        score = float(f1_score(y_val, preds, zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_thr = float(thr)
    return best_thr


def _evaluate_model(clf: Any, X_test: np.ndarray, y_test: np.ndarray, threshold: float) -> Dict[str, Any]:
    y_prob = clf.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(np.int8)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_test, y_prob)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "fpr": fpr,
        "fnr": fnr,
        "threshold": float(threshold),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def _fit_and_calibrate(
    name: str,
    clf: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
) -> Tuple[Any, float]:
    if name == "ANN":
        X_tr_bal, y_tr_bal = _oversample_minority(X_train, y_train, seed=seed)
        clf.fit(X_tr_bal, y_tr_bal)
    else:
        clf.fit(X_train, y_train)

    val_prob = clf.predict_proba(X_val)[:, 1]
    threshold = _tune_threshold(y_val, val_prob)
    return clf, threshold


def main() -> None:
    print("1. Loading and cleaning Drebin-215 dataset...")
    X, y, dataset_stats = load_and_clean_drebin()
    print(f"   Dataset stats: {dataset_stats}")

    print("2. Splitting dataset (60% train / 20% val / 20% test, stratified)...")
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(X, y, random_state=42)

    print(f"3. Computing permutation feature importance on validation set (top {TOP_K})...")
    selected_features, norm_importances, ranking_records = compute_and_select_features(
        X_train, y_train, X_val, y_val, top_k=TOP_K, random_state=42
    )

    X_train_sel = X_train[selected_features].to_numpy(dtype=np.int8)
    X_val_sel = X_val[selected_features].to_numpy(dtype=np.int8)
    X_test_sel = X_test[selected_features].to_numpy(dtype=np.int8)
    y_train_np = y_train.to_numpy(dtype=np.int8)
    y_val_np = y_val.to_numpy(dtype=np.int8)
    y_test_np = y_test.to_numpy(dtype=np.int8)

    scale_pos_weight = float(np.sum(y_train_np == 0) / max(1, np.sum(y_train_np == 1)))

    models_dir = ROOT / "models"
    results_dir = ROOT / "results"
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    schema_payload = {
        "selected_features": selected_features,
        "normalized_importances": [float(x) for x in norm_importances],
        "ranking_records": ranking_records,
        "dataset_stats": dataset_stats,
        "split_sizes": {
            "train": int(len(X_train)),
            "val": int(len(X_val)),
            "test": int(len(X_test)),
        },
        "classifiers": CLASSIFIER_NAMES,
    }
    (models_dir / "feature_schema.json").write_text(json.dumps(schema_payload, indent=2), encoding="utf-8")

    print("4. Evaluating clean-data baseline...")
    clean_baseline: Dict[str, Any] = {}
    for name, clf in _build_classifiers(seed=42, scale_pos_weight=scale_pos_weight).items():
        clf, thr = _fit_and_calibrate(name, clf, X_train_sel, y_train_np, X_val_sel, y_val_np, seed=42)
        clean_baseline[name] = _evaluate_model(clf, X_test_sel, y_test_np, threshold=thr)
        print(
            f"   [Clean] {name:<12}: F1={clean_baseline[name]['f1']:.4f}, "
            f"PR-AUC={clean_baseline[name]['pr_auc']:.4f}, thr={thr:.2f}"
        )

    print("5. Running LDP experiments across epsilons, strategies, and seeds...")
    ldp_results: List[Dict[str, Any]] = []

    for eps_total in EPSILONS:
        for strategy in STRATEGIES:
            eps_vec = allocate_budget(norm_importances, eps_total, method=strategy)
            assert verify_composition(eps_vec, eps_total), f"Composition failed for {strategy}, eps={eps_total}"

            per_clf_runs: Dict[str, List[Dict[str, Any]]] = {name: [] for name in CLASSIFIER_NAMES}

            for seed in SEEDS:
                rng_train = np.random.default_rng(seed * 100 + int(eps_total))
                rng_val = np.random.default_rng(seed * 500 + int(eps_total) + 3)
                rng_test = np.random.default_rng(seed * 1000 + int(eps_total) + 7)

                X_train_priv = randomized_response(X_train_sel, eps_vec, rng=rng_train)
                X_val_priv = randomized_response(X_val_sel, eps_vec, rng=rng_val)
                X_test_priv = randomized_response(X_test_sel, eps_vec, rng=rng_test)

                for name, clf in _build_classifiers(seed=seed, scale_pos_weight=scale_pos_weight).items():
                    clf, thr = _fit_and_calibrate(
                        name, clf, X_train_priv, y_train_np, X_val_priv, y_val_np, seed=seed
                    )
                    metrics = _evaluate_model(clf, X_test_priv, y_test_np, threshold=thr)
                    per_clf_runs[name].append(metrics)

                    # Save calibrated model bundle for web app inference (seed 42)
                    if seed == 42:
                        model_key = name.lower()
                        model_path = models_dir / f"{model_key}_{strategy}_eps{int(eps_total)}.joblib"
                        joblib.dump({"model": clf, "threshold": thr}, model_path)

            for name, runs in per_clf_runs.items():
                summary: Dict[str, Any] = {
                    "epsilon": eps_total,
                    "strategy": strategy,
                    "classifier": name,
                    "n_seeds": len(SEEDS),
                    "threshold_mean": float(np.mean([r["threshold"] for r in runs])),
                }
                for metric_key in ["accuracy", "precision", "recall", "f1", "pr_auc", "roc_auc", "fpr", "fnr"]:
                    vals = [r[metric_key] for r in runs]
                    summary[f"{metric_key}_mean"] = float(np.mean(vals))
                    summary[f"{metric_key}_std"] = float(np.std(vals))
                summary["confusion_matrix"] = runs[0]["confusion_matrix"]
                ldp_results.append(summary)

                print(
                    f"   [eps={eps_total:>4}, {strategy:<10}, {name:<12}] "
                    f"F1={summary['f1_mean']:.4f}±{summary['f1_std']:.4f}, "
                    f"PR-AUC={summary['pr_auc_mean']:.4f}, thr={summary['threshold_mean']:.2f}"
                )

    output = {
        "dataset_stats": dataset_stats,
        "split_sizes": schema_payload["split_sizes"],
        "classifiers": CLASSIFIER_NAMES,
        "selected_features": selected_features,
        "ranking_records": ranking_records,
        "clean_baseline": clean_baseline,
        "ldp_results": ldp_results,
    }
    (results_dir / "experiment_results.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    print("Done! Results saved to results/experiment_results.json and models/")


if __name__ == "__main__":
    main()
