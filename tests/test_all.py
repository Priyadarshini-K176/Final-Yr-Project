"""
Unit and integration tests for LDP Android Malware Detection.
"""

from __future__ import annotations

import asyncio
import io
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi import HTTPException, UploadFile

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from privacy.ldp import (
    allocate_budget,
    compute_flip_probabilities,
    randomized_response,
    verify_composition,
)
from feature_extraction.apk_extractor import APKExtractionError, extract_apk_features, map_features_to_vector
from ml_pipeline.data_prep import load_and_clean_drebin, split_dataset
from backend.app import (
    LocalVectorScanRequest,
    dashboard_summary,
    features_importance,
    privacy_allocation,
    scan_apk,
    scan_local_vector,
)
from backend.database import init_db


def test_budget_allocation_and_composition():
    importances = np.array([0.4, 0.3, 0.2, 0.1, 0.0], dtype=np.float64)
    for eps_total in [1.0, 2.0, 4.0, 8.0, 16.0]:
        for method in ["uniform", "importance", "inverse"]:
            eps = allocate_budget(importances, eps_total, method=method)
            assert len(eps) == len(importances)
            assert np.all(eps > 0)
            assert verify_composition(eps, eps_total, tol=1e-6)

        eps_imp = allocate_budget(importances, eps_total, method="importance")
        assert eps_imp[0] > eps_imp[3]

        eps_inv = allocate_budget(importances, eps_total, method="inverse")
        assert eps_inv[4] > eps_inv[0]


def test_randomized_response_probabilities():
    rng = np.random.default_rng(123)
    eps = np.array([1.0, 4.0])
    X = np.ones((20000, 2), dtype=np.int8)
    X_priv = randomized_response(X, eps, rng=rng)

    expected_keep = 1.0 - compute_flip_probabilities(eps)
    empirical_keep = np.mean(X_priv == 1, axis=0)
    assert np.allclose(empirical_keep, expected_keep, atol=0.02)


def test_feature_mapping_and_invalid_apk(tmp_path: Path):
    schema = ["SEND_SMS", "INTERNET", "TelephonyManager.getDeviceId"]
    tokens = {"android.permission.SEND_SMS", "android.permission.INTERNET"}
    vec = map_features_to_vector(tokens, schema)
    assert vec.tolist() == [1, 1, 0]

    bad_apk = tmp_path / "not_an_apk.apk"
    bad_apk.write_bytes(b"not a zip archive")
    with pytest.raises(APKExtractionError):
        extract_apk_features(bad_apk, schema)


def test_dataset_split_no_leakage():
    X, y, stats = load_and_clean_drebin()
    assert stats["clean_rows"] > 7000
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(X, y, random_state=42)
    assert len(set(X_train.index) & set(X_test.index)) == 0
    assert len(set(X_val.index) & set(X_test.index)) == 0


def test_api_endpoints_and_synthetic_scan():
    init_db()

    summary = dashboard_summary()
    assert "counts" in summary

    imp = features_importance()
    top_k = imp["top_k"]
    assert top_k == 40

    alloc = privacy_allocation(epsilon=4.0, strategy="importance")
    assert alloc["allocations"]["importance"]["composition_valid"] is True

    # Test all 3 classifiers with a synthetic vector
    for clf_name in ["XGBoost", "RandomForest", "ANN"]:
        res = scan_local_vector(
            LocalVectorScanRequest(
                app_identifier=f"com.example.{clf_name.lower()}",
                sha256="deadbeef12345678",
                randomized_vector=[1] * top_k,
                epsilon=16.0,
                strategy="importance",
                classifier=clf_name,
            )
        )
        assert res["predicted_class"] in ("MALWARE", "BENIGN")
        assert res["classifier"] == clf_name

    # Invalid APK upload raises HTTPException(400)
    bad_upload = UploadFile(filename="bad.apk", file=io.BytesIO(b"invalid-bytes"))
    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(scan_apk(file=bad_upload, epsilon=4.0, strategy="importance", classifier="XGBoost"))
    assert exc_info.value.status_code == 400
