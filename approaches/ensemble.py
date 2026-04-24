"""Ensemble: stacking of all 7 approaches."""

from __future__ import annotations

from typing import Dict, List

import numpy as np

try:
    import lightgbm as lgb

    _USE_LGB = True
except ImportError:
    _USE_LGB = False

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler


def fit_and_score(
    ps: List[int],
    labels: List[int],
    scores_dict: Dict[str, Dict[int, float]],
) -> Dict[int, float]:
    """Fit stacking ensemble. scores_dict keys: score_1..score_7."""
    feature_names = [f"score_{i}" for i in range(1, 8)]
    X = np.array(
        [[scores_dict[name].get(p, 0.5) for name in feature_names] for p in ps],
        dtype=np.float64,
    )
    y = np.array(labels, dtype=int)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(ps))

    for train_idx, val_idx in skf.split(X_scaled, y):
        X_tr, y_tr = X_scaled[train_idx], y[train_idx]
        X_val = X_scaled[val_idx]
        if _USE_LGB:
            clf = lgb.LGBMClassifier(
                n_estimators=200,
                learning_rate=0.03,
                random_state=42,
                verbose=-1,
                n_jobs=1,
            )
        else:
            clf = LogisticRegression(max_iter=1000, random_state=42)
        clf.fit(X_tr, y_tr)
        oof[val_idx] = clf.predict_proba(X_val)[:, 1]

    return {p: float(s) for p, s in zip(ps, oof)}
