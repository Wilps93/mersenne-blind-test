"""Approach #3: Digital X-Ray.

Features: [Mp mod q_i for q_i in first_1000_primes] + trial-factor flags.
Model: LightGBM 5-fold OOF (or GradientBoostingClassifier fallback).
"""

from __future__ import annotations

import math
import threading
from typing import Dict, List

import numpy as np
from sympy import primerange

try:
    import lightgbm as lgb

    _USE_LGB = True
except ImportError:
    _USE_LGB = False

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold

_CACHE: Dict[int, float] = {}
_LOCK = threading.Lock()
_MODEL_FITTED = False
_OOF_SCORES: Dict[int, float] = {}

_FIRST_1000_PRIMES: List[int] = list(primerange(2, 7920))[:1000]


def _features(p: int) -> np.ndarray:
    Mp = (1 << p) - 1
    feats = [Mp % q for q in _FIRST_1000_PRIMES]
    # Trial factor flags: check q = 2kp+1 for small k
    tf_flags = []
    for k in range(1, 20):
        q = 2 * k * p + 1
        if q % 8 in (1, 7) and (Mp % q == 0):
            tf_flags.append(1)
        else:
            tf_flags.append(0)
    return np.array(feats + tf_flags, dtype=np.float64)


def fit_and_score(ps: List[int], labels: List[int]) -> Dict[int, float]:
    """Fit model with 5-fold OOF CV and return {p: oof_score}."""
    global _MODEL_FITTED, _OOF_SCORES

    X = np.array([_features(p) for p in ps])
    y = np.array(labels, dtype=int)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(ps))

    for train_idx, val_idx in skf.split(X, y):
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_val = X[val_idx]

        if _USE_LGB:
            clf = lgb.LGBMClassifier(
                n_estimators=100,
                learning_rate=0.05,
                random_state=42,
                verbose=-1,
                n_jobs=1,
            )
        else:
            clf = GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.05,
                random_state=42,
            )
        clf.fit(X_tr, y_tr)
        oof[val_idx] = clf.predict_proba(X_val)[:, 1]

    result = {p: float(s) for p, s in zip(ps, oof)}
    with _LOCK:
        _OOF_SCORES.update(result)
        _MODEL_FITTED = True
    return result


def score(p: int) -> float:
    """Return OOF score if available, else feature-based heuristic."""
    with _LOCK:
        if p in _OOF_SCORES:
            return _OOF_SCORES[p]
    # Fallback: simple heuristic
    Mp = (1 << p) - 1
    # Check trial factors
    for k in range(1, 50):
        q = 2 * k * p + 1
        if q % 8 in (1, 7) and Mp % q == 0:
            return 0.01  # definitely composite
    return 0.5
