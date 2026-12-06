"""
FastAPI Backend for Importance-Guided Privacy Allocation for Android Malware Detection Using LDP.

Architecture & Trust Boundary:
- Local Client / Trusted Extractor:
  1. Extracts static features from APK (never executes APK).
  2. Maps features to frozen 40-feature schema.
  3. Applies feature-wise Binary Randomized Response locally BEFORE sending
     the randomized vector to the server classifier.
- Central Server:
  1. Validates allowed privacy settings (epsilon in {1,2,4,8,16}, strategy, classifier).
  2. Runs trained LDP-compatible classifier (XGBoost, RandomForest, or ANN) with its
     validation-calibrated decision threshold on the randomized vector.
  3. Logs scan metadata (without storing raw sensitive feature vectors) to SQLite.
"""

from __future__ import annotations

import json
import logging
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.database import get_scan, get_summary_counts, init_db, insert_scan, list_scans
from feature_extraction.apk_extractor import APKExtractionError, extract_apk_features
from privacy.ldp import (
    allocate_budget,
    compute_flip_probabilities,
    randomized_response,
    verify_composition,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ldp-malware-api")

ALLOWED_EPSILONS = {1.0, 2.0, 4.0, 8.0, 16.0}
ALLOWED_STRATEGIES = {"uniform", "importance", "inverse"}
ALLOWED_CLASSIFIERS = {"XGBoost", "RandomForest", "ANN"}
MAX_APK_SIZE_BYTES = 50 * 1024 * 1024  # 50 MB

MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

app = FastAPI(
    title="LDP Android Malware Detection API",
    version="1.1.0",
    description="Importance-Guided Privacy Allocation for Android Malware Detection Using Local Differential Privacy",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def on_startup() -> None:
    init_db()


def _load_schema() -> Dict[str, Any]:
    schema_path = MODELS_DIR / "feature_schema.json"
    if not schema_path.exists():
        raise HTTPException(
            status_code=503,
            detail="Model schema not found. Please run experiments/run_experiments.py first.",
        )
    return json.loads(schema_path.read_text(encoding="utf-8"))


def _load_results() -> Dict[str, Any]:
    res_path = RESULTS_DIR / "experiment_results.json"
    if not res_path.exists():
        raise HTTPException(
            status_code=503,
            detail="Experiment results not found. Please run experiments/run_experiments.py first.",
        )
    return json.loads(res_path.read_text(encoding="utf-8"))


def _load_model_bundle(classifier: str, strategy: str, epsilon: float) -> Dict[str, Any]:
    model_path = MODELS_DIR / f"{classifier.lower()}_{strategy}_eps{int(epsilon)}.joblib"
    if not model_path.exists():
        raise HTTPException(
            status_code=503,
            detail=f"Trained model {model_path.name} not found. Run experiments/run_experiments.py.",
        )
    loaded = joblib.load(model_path)
    bundle = loaded if (isinstance(loaded, dict) and "model" in loaded) else {"model": loaded, "threshold": 0.5}
    if hasattr(bundle["model"], "n_jobs"):
        bundle["model"].n_jobs = 1
    return bundle


def _validate_params(epsilon: float, strategy: str, classifier: str = "XGBoost") -> None:
    if float(epsilon) not in ALLOWED_EPSILONS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid epsilon={epsilon}. Allowed values: {sorted(ALLOWED_EPSILONS)}",
        )
    if strategy not in ALLOWED_STRATEGIES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid strategy={strategy!r}. Allowed values: {sorted(ALLOWED_STRATEGIES)}",
        )
    if classifier not in ALLOWED_CLASSIFIERS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid classifier={classifier!r}. Allowed values: {sorted(ALLOWED_CLASSIFIERS)}",
        )


class LocalVectorScanRequest(BaseModel):
    app_identifier: str = Field(..., min_length=1, max_length=200)
    sha256: str = Field(..., min_length=8, max_length=128)
    randomized_vector: List[int] = Field(..., min_length=1)
    epsilon: float = 4.0
    strategy: str = "importance"
    classifier: str = "XGBoost"


@app.get("/api/dashboard/summary")
def dashboard_summary() -> Dict[str, Any]:
    counts = get_summary_counts()
    recent = list_scans(limit=5)
    results = _load_results()
    return {
        "counts": counts,
        "recent_scans": recent,
        "dataset_stats": results["dataset_stats"],
        "clean_baseline": results["clean_baseline"],
    }


@app.get("/api/features/importance")
def features_importance() -> Dict[str, Any]:
    schema = _load_schema()
    return {
        "top_k": len(schema["selected_features"]),
        "selected_features": schema["selected_features"],
        "ranking_records": schema["ranking_records"],
    }


@app.get("/api/privacy/allocation")
def privacy_allocation(
    epsilon: float = Query(4.0),
    strategy: str = Query("importance"),
) -> Dict[str, Any]:
    _validate_params(epsilon, strategy)
    schema = _load_schema()
    importances = np.array(schema["normalized_importances"], dtype=np.float64)

    allocations: Dict[str, Any] = {}
    for strat in ["uniform", "importance", "inverse"]:
        eps_vec = allocate_budget(importances, epsilon, method=strat)
        p_flip = compute_flip_probabilities(eps_vec)
        allocations[strat] = {
            "sum_epsilon": float(np.sum(eps_vec)),
            "composition_valid": verify_composition(eps_vec, epsilon),
            "per_feature": [
                {
                    "feature": feat,
                    "importance": float(imp),
                    "epsilon_i": float(e_i),
                    "flip_probability": float(pf),
                }
                for feat, imp, e_i, pf in zip(
                    schema["selected_features"], importances, eps_vec, p_flip
                )
            ],
        }

    return {
        "epsilon_total": epsilon,
        "selected_strategy": strategy,
        "allocations": allocations,
    }


@app.get("/api/models/metrics")
def models_metrics() -> Dict[str, Any]:
    return _load_results()


@app.post("/api/scan")
async def scan_apk(
    file: UploadFile = File(...),
    epsilon: float = Form(4.0),
    strategy: str = Form("importance"),
    classifier: str = Form("XGBoost"),
) -> Dict[str, Any]:
    _validate_params(epsilon, strategy, classifier)
    if not file.filename or not file.filename.lower().endswith(".apk"):
        raise HTTPException(status_code=400, detail="Only .apk files are supported.")

    content = await file.read()
    if len(content) == 0:
        raise HTTPException(status_code=400, detail="Uploaded APK file is empty.")
    if len(content) > MAX_APK_SIZE_BYTES:
        raise HTTPException(status_code=413, detail="APK file exceeds 50 MB limit.")

    schema = _load_schema()
    selected_features = schema["selected_features"]
    importances = np.array(schema["normalized_importances"], dtype=np.float64)

    tmp = tempfile.NamedTemporaryFile(suffix=".apk", delete=False)
    try:
        tmp.write(content)
        tmp.close()
        try:
            raw_vec, metadata = extract_apk_features(tmp.name, selected_features)
        except APKExtractionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        Path(tmp.name).unlink(missing_ok=True)

    # Local Differential Privacy: randomize feature vector BEFORE server inference
    eps_vec = allocate_budget(importances, epsilon, method=strategy)
    priv_vec = randomized_response(raw_vec, eps_vec)

    bundle = _load_model_bundle(classifier, strategy, epsilon)
    clf = bundle["model"]
    threshold = float(bundle["threshold"])

    prob_malware = float(clf.predict_proba(priv_vec.reshape(1, -1))[0, 1])
    predicted_class = "MALWARE" if prob_malware >= threshold else "BENIGN"

    matched_count = len(metadata["matched_features"])
    notes = (
        f"Model={classifier} (thr={threshold:.2f}); extracted {metadata['permissions_count']} permissions, "
        f"{matched_count}/{len(selected_features)} schema features matched. "
        f"LDP ({strategy}, eps={epsilon}) applied locally before inference."
    )

    scan_id = insert_scan(
        app_identifier=metadata["package_name"],
        sha256=metadata["sha256"],
        predicted_class=predicted_class,
        malware_probability=prob_malware,
        privacy_method=strategy,
        epsilon=epsilon,
        matched_features_count=matched_count,
        notes=notes,
    )

    return {
        "scan_id": scan_id,
        "app_identifier": metadata["package_name"],
        "sha256": metadata["sha256"],
        "classifier": classifier,
        "decision_threshold": round(threshold, 4),
        "predicted_class": predicted_class,
        "malware_probability": round(prob_malware, 4),
        "probability_disclaimer": (
            "Model probability reflects classifier confidence on LDP-randomized features, "
            "not absolute certainty. Under low epsilon, Binary Randomized Response introduces "
            "random bit flips that affect individual predictions."
        ),
        "privacy_settings": {
            "strategy": strategy,
            "epsilon_total": epsilon,
            "composition_verified": verify_composition(eps_vec, epsilon),
        },
        "extraction_summary": {
            "permissions_count": metadata["permissions_count"],
            "matched_features_count": matched_count,
            "matched_features": metadata["matched_features"],
        },
    }


@app.post("/api/scan/local-vector")
def scan_local_vector(req: LocalVectorScanRequest) -> Dict[str, Any]:
    """
    Endpoint for clients that already performed APK extraction and LDP randomization
    on-device and only transmit the randomized binary vector.
    """
    _validate_params(req.epsilon, req.strategy, req.classifier)
    schema = _load_schema()
    d = len(schema["selected_features"])
    if len(req.randomized_vector) != d:
        raise HTTPException(
            status_code=400,
            detail=f"Expected {d} binary features, got {len(req.randomized_vector)}.",
        )
    if any(v not in (0, 1) for v in req.randomized_vector):
        raise HTTPException(status_code=400, detail="randomized_vector must contain only 0 or 1.")

    vec = np.array(req.randomized_vector, dtype=np.int8).reshape(1, -1)
    bundle = _load_model_bundle(req.classifier, req.strategy, req.epsilon)
    clf = bundle["model"]
    threshold = float(bundle["threshold"])

    prob_malware = float(clf.predict_proba(vec)[0, 1])
    predicted_class = "MALWARE" if prob_malware >= threshold else "BENIGN"

    scan_id = insert_scan(
        app_identifier=req.app_identifier,
        sha256=req.sha256,
        predicted_class=predicted_class,
        malware_probability=prob_malware,
        privacy_method=req.strategy,
        epsilon=req.epsilon,
        matched_features_count=int(np.sum(vec)),
        notes=f"Pre-randomized local vector submitted by client (model={req.classifier}, thr={threshold:.2f}).",
    )

    return {
        "scan_id": scan_id,
        "app_identifier": req.app_identifier,
        "sha256": req.sha256,
        "classifier": req.classifier,
        "decision_threshold": round(threshold, 4),
        "predicted_class": predicted_class,
        "malware_probability": round(prob_malware, 4),
        "probability_disclaimer": (
            "Model probability reflects classifier confidence on LDP-randomized features, "
            "not absolute certainty."
        ),
        "privacy_settings": {"strategy": req.strategy, "epsilon_total": req.epsilon},
    }


@app.get("/api/scans")
def get_scans(limit: int = Query(50, ge=1, le=200)) -> List[Dict[str, Any]]:
    return list_scans(limit=limit)


@app.get("/api/scans/{scan_id}")
def get_scan_detail(scan_id: int) -> Dict[str, Any]:
    row = get_scan(scan_id)
    if not row:
        raise HTTPException(status_code=404, detail="Scan record not found.")
    return row


FRONTEND_DIST = ROOT / "frontend" / "dist"
if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")
