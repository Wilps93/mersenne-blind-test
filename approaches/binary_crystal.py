"""Approach #6: Binary Crystal.

Bit matrix from LLT subsequence, features: density, autocorrelation, 2D-FFT.
MLPClassifier with CV.
"""

from __future__ import annotations

import math
import threading
from typing import Dict, List

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

_OOF_SCORES: Dict[int, float] = {}
_LOCK = threading.Lock()

try:
    import gmpy2

    def _mpz(x):
        return gmpy2.mpz(x)

except ImportError:

    def _mpz(x):
        return x


def _build_bit_matrix(p: int) -> np.ndarray:
    Mp = _mpz((1 << p) - 1)
    K = min(int(math.isqrt(p)), 64)
    J = min(p, 256)
    B = np.zeros((K, J), dtype=np.float32)
    s = _mpz(4)
    for k in range(K):
        s = (s * s - _mpz(2)) % Mp
        bits = int(s)
        for j in range(J):
            B[k, j] = (bits >> j) & 1
    return B


def _features(p: int) -> np.ndarray:
    B = _build_bit_matrix(p)
    K, J = B.shape
    feats = []
    # Density
    feats.append(float(B.mean()))
    # Row autocorrelation (lag-1)
    if K > 1:
        ac_vals = [
            np.corrcoef(B[i], B[i + 1])[0, 1]
            for i in range(K - 1)
            if np.std(B[i]) > 0 and np.std(B[i + 1]) > 0
        ]
        ac = float(np.mean(ac_vals)) if ac_vals else 0.0
    else:
        ac = 0.0
    feats.append(ac)
    # Column mean std
    feats.append(float(B.std(axis=0).mean()))
    # 2D-FFT: top-10 magnitudes (flattened); pad to exactly 10 elements
    fft = np.abs(np.fft.fft2(B))
    fft_sorted = np.sort(fft.ravel())[::-1]
    fft_flat = np.zeros(10, dtype=np.float64)
    n_take = min(10, len(fft_sorted))
    fft_flat[:n_take] = fft_sorted[:n_take]
    fft_norm = fft_flat / (fft_flat.sum() + 1e-9)
    feats.extend(fft_norm.tolist())
    return np.array(feats, dtype=np.float64)


def fit_and_score(ps: List[int], labels: List[int]) -> Dict[int, float]:
    """Fit MLP with 5-fold OOF CV and return {p: oof_score}."""
    X = np.array([_features(p) for p in ps])
    y = np.array(labels, dtype=int)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(ps))

    for train_idx, val_idx in skf.split(X_scaled, y):
        X_tr, y_tr = X_scaled[train_idx], y[train_idx]
        X_val = X_scaled[val_idx]
        clf = MLPClassifier(
            hidden_layer_sizes=(64, 32),
            max_iter=200,
            random_state=42,
        )
        clf.fit(X_tr, y_tr)
        oof[val_idx] = clf.predict_proba(X_val)[:, 1]

    result = {p: float(s) for p, s in zip(ps, oof)}
    with _LOCK:
        _OOF_SCORES.update(result)
    return result


def score(p: int) -> float:
    """Return OOF score if available, else feature-based heuristic."""
    with _LOCK:
        if p in _OOF_SCORES:
            return _OOF_SCORES[p]
    feats = _features(p)
    # Simple heuristic: density close to 0.5 → more "random" → higher score
    density = feats[0]
    return float(1.0 - abs(density - 0.5) * 2)
