"""
Static APK feature extraction using Androguard.
Never executes uploaded APKs. Validates file format and maps extracted
permissions, intent actions, DEX strings, and API signatures to the frozen training schema.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List, Set, Tuple, Any

import numpy as np


class APKExtractionError(Exception):
    """Raised when an uploaded file is invalid or static analysis fails."""


def map_features_to_vector(extracted_tokens: Set[str], schema_features: List[str]) -> np.ndarray:
    """
    Convert a set of extracted static feature tokens into a binary vector
    aligned with schema_features.
    """
    vec = np.zeros(len(schema_features), dtype=np.int8)
    lowered = {t.lower() for t in extracted_tokens}

    for i, feat in enumerate(schema_features):
        f_low = feat.lower()
        if feat in extracted_tokens or f_low in lowered:
            vec[i] = 1
            continue
        # Match short permission/API names (e.g., SEND_SMS in android.permission.SEND_SMS)
        if any(tok.endswith("." + f_low) or f_low in tok for tok in lowered):
            vec[i] = 1
    return vec


def extract_apk_features(
    apk_path: str | Path,
    schema_features: List[str],
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Safely perform static analysis on an APK file using Androguard.

    Returns
    -------
    feature_vector : np.ndarray of shape (len(schema_features),) with values in {0, 1}
    metadata : dict with sha256, package_name, permissions_count, matched_features
    """
    path = Path(apk_path)
    if not path.exists() or not path.is_file():
        raise APKExtractionError("APK file does not exist.")

    raw_bytes = path.read_bytes()
    if len(raw_bytes) < 4 or raw_bytes[:4] != b"PK\x03\x04":
        raise APKExtractionError("Invalid APK format: file is not a valid ZIP/APK archive.")

    sha256 = hashlib.sha256(raw_bytes).hexdigest()

    try:
        from androguard.misc import AnalyzeAPK
    except ImportError as exc:
        raise APKExtractionError("Androguard is not installed in the environment.") from exc

    try:
        a, d_list, dx = AnalyzeAPK(str(path))
    except Exception as exc:
        raise APKExtractionError(f"Androguard failed to parse APK: {exc}") from exc

    tokens: Set[str] = set()

    # 1. Permissions
    permissions = a.get_permissions() or []
    for perm in permissions:
        tokens.add(perm)
        if "." in perm:
            tokens.add(perm.split(".")[-1])

    # 2. Activities, Services, Receivers, and Intent Filter Actions
    for item_type, comp_list in [
        ("activity", a.get_activities() or []),
        ("service", a.get_services() or []),
        ("receiver", a.get_receivers() or []),
    ]:
        for comp in comp_list:
            tokens.add(comp)
            try:
                filters = a.get_intent_filters(item_type, comp) or {}
                for action in filters.get("action", []):
                    tokens.add(action)
            except Exception:
                pass

    # 3. API calls & class references from DEX analysis (normalized to dot format too)
    if dx is not None:
        try:
            for method in dx.get_methods():
                m_obj = method.get_method()
                cls_raw = m_obj.get_class_name()  # e.g., Ljava/lang/Class;
                m_name = m_obj.get_name()         # e.g., getCanonicalName
                cls_dot = cls_raw.strip("L;").replace("/", ".")
                tokens.add(m_name)
                tokens.add(cls_dot)
                tokens.add(f"{cls_dot}.{m_name}")
                tokens.add(f"L{cls_dot}.{m_name}")
                # Short class.method (e.g., TelephonyManager.getDeviceId)
                short_cls = cls_dot.split(".")[-1]
                tokens.add(f"{short_cls}.{m_name}")
        except Exception:
            pass

    # 4. DEX strings (catches paths/commands like /system/bin, chmod, remount)
    for dex in d_list or []:
        try:
            for s in dex.get_strings():
                if isinstance(s, str) and len(s) <= 120:
                    tokens.add(s)
        except Exception:
            pass

    feature_vector = map_features_to_vector(tokens, schema_features)
    matched_features = [
        feat for feat, val in zip(schema_features, feature_vector) if int(val) == 1
    ]

    metadata = {
        "sha256": sha256,
        "package_name": a.get_package() or "unknown",
        "permissions_count": len(permissions),
        "matched_features": matched_features,
    }
    return feature_vector, metadata
