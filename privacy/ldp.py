"""
Local Differential Privacy (LDP) mechanisms for binary feature vectors.

Implements:
1. Feature-wise privacy budget allocation:
   - Uniform: epsilon_i = epsilon_total / d
   - Importance-guided: epsilon_i proportional to normalized feature importance
   - Inverse: epsilon_i proportional to 1 / (importance_i + smoothing)
   With optional [eps_min, eps_max] bounds enforced via exact bisection
   projection so that sum(epsilon_i) == epsilon_total under basic sequential
   composition.
2. Binary Randomized Response (RR) per feature:
   P(output = original) = exp(epsilon_i) / (1 + exp(epsilon_i))
   P(output = flipped)  = 1 / (1 + exp(epsilon_i))
"""

from __future__ import annotations

import numpy as np


def _project_to_bounded_simplex(
    raw_weights: np.ndarray,
    total: float,
    eps_min: float,
    eps_max: float | None,
) -> np.ndarray:
    """
    Find lambda > 0 such that sum(clip(lambda * raw_weights, eps_min, eps_max)) == total.
    Uses bisection, which is exact and monotone for non-negative raw_weights.
    """
    d = len(raw_weights)
    if eps_max is None:
        eps_max = total

    if eps_min * d > total + 1e-9:
        raise ValueError(
            f"Infeasible bounds: eps_min ({eps_min}) * d ({d}) = {eps_min * d:.4f} > total ({total})."
        )
    if eps_max * d < total - 1e-9:
        raise ValueError(
            f"Infeasible bounds: eps_max ({eps_max}) * d ({d}) = {eps_max * d:.4f} < total ({total})."
        )

    w = np.maximum(raw_weights, 1e-12)

    def _sum_clipped(lam: float) -> float:
        return float(np.sum(np.clip(lam * w, eps_min, eps_max)))

    lo = 0.0
    hi = total / np.min(w) + 1.0
    while _sum_clipped(hi) < total:
        hi *= 2.0

    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if _sum_clipped(mid) < total:
            lo = mid
        else:
            hi = mid

    eps = np.clip(0.5 * (lo + hi) * w, eps_min, eps_max)
    # Correct any tiny floating-point residual on the largest element
    residual = total - float(np.sum(eps))
    if abs(residual) > 0:
        idx = int(np.argmax(eps))
        eps[idx] += residual
    return eps


def allocate_budget(
    importances: np.ndarray,
    epsilon_total: float,
    method: str = "importance",
    eps_min: float = 0.01,
    eps_max: float | None = None,
    smoothing: float = 0.01,
) -> np.ndarray:
    """
    Allocate total privacy budget epsilon_total across d features.

    Parameters
    ----------
    importances : array-like of shape (d,)
        Non-negative feature importance scores.
    epsilon_total : float
        Total privacy budget (> 0) under basic sequential composition.
    method : {'uniform', 'importance', 'inverse'}
        Allocation strategy.
    eps_min : float
        Minimum per-feature epsilon (default 0.01).
    eps_max : float or None
        Maximum per-feature epsilon (default None -> epsilon_total).
    smoothing : float
        Smoothing constant alpha > 0 for inverse allocation: 1 / (imp + alpha).

    Returns
    -------
    epsilons : np.ndarray of shape (d,)
        Per-feature privacy budgets summing to epsilon_total.
    """
    if epsilon_total <= 0:
        raise ValueError("epsilon_total must be positive.")

    imp = np.asarray(importances, dtype=np.float64)
    if imp.ndim != 1 or len(imp) == 0:
        raise ValueError("importances must be a non-empty 1D array.")
    if np.any(imp < 0):
        raise ValueError("importances must be non-negative.")

    d = len(imp)
    # Normalize importances to sum to 1 (fallback to uniform if all zero)
    imp_sum = float(np.sum(imp))
    norm_imp = imp / imp_sum if imp_sum > 0 else np.full(d, 1.0 / d)

    if method == "uniform":
        eps = np.full(d, epsilon_total / d, dtype=np.float64)
        return eps
    elif method == "importance":
        raw_weights = norm_imp + 1e-6  # tiny floor so zero-importance features can still be projected
        return _project_to_bounded_simplex(raw_weights, epsilon_total, eps_min, eps_max)
    elif method == "inverse":
        if smoothing <= 0:
            raise ValueError("smoothing must be > 0 for inverse allocation.")
        raw_weights = 1.0 / (norm_imp + smoothing)
        return _project_to_bounded_simplex(raw_weights, epsilon_total, eps_min, eps_max)
    else:
        raise ValueError(f"Unknown allocation method: {method!r}. Use 'uniform', 'importance', or 'inverse'.")


def compute_flip_probabilities(epsilons: np.ndarray) -> np.ndarray:
    """
    Compute per-feature flip probability p_flip = 1 / (1 + exp(epsilon_i)).
    """
    eps = np.asarray(epsilons, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(eps))


def randomized_response(
    X: np.ndarray,
    epsilons: np.ndarray,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Apply binary randomized response independently to each feature.

    For feature i with privacy parameter epsilon_i:
      P(output = original) = exp(epsilon_i) / (1 + exp(epsilon_i))
      P(output = flipped)  = 1 / (1 + exp(epsilon_i))

    Parameters
    ----------
    X : array-like of shape (n_samples, d) or (d,)
        Binary feature matrix/vector with values in {0, 1}.
    epsilons : array-like of shape (d,)
        Per-feature privacy budgets.
    rng : np.random.Generator or None
        Random number generator for reproducibility.

    Returns
    -------
    X_priv : np.ndarray
        Randomized binary feature matrix/vector with the same shape as X.
    """
    if rng is None:
        rng = np.random.default_rng()

    X_arr = np.asarray(X, dtype=np.int8)
    eps = np.asarray(epsilons, dtype=np.float64)

    is_1d = X_arr.ndim == 1
    if is_1d:
        X_arr = X_arr.reshape(1, -1)

    if X_arr.shape[1] != len(eps):
        raise ValueError(f"Feature count mismatch: X has {X_arr.shape[1]} features, epsilons has {len(eps)}.")

    p_flip = compute_flip_probabilities(eps)
    u = rng.random(size=X_arr.shape)
    flip_mask = (u < p_flip).astype(np.int8)
    X_priv = np.bitwise_xor(X_arr, flip_mask)

    return X_priv.ravel() if is_1d else X_priv


def verify_composition(epsilons: np.ndarray, epsilon_total: float, tol: float = 1e-6) -> bool:
    """Verify that sum(epsilons) == epsilon_total within tolerance."""
    return abs(float(np.sum(epsilons)) - float(epsilon_total)) <= tol
