"""Вычисление метрик: AUC-ROC, Average Precision, Precision@K, Recall@P=0.95."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve


def compute_metrics(
    labels: Sequence[int],
    scores: Sequence[float],
    k: int | None = None,
) -> dict[str, float]:
    """
    Вычислить набор метрик для бинарного классификатора.

    Parameters
    ----------
    labels  : бинарные метки (0/1)
    scores  : непрерывные скоры (выше = вероятнее простое)
    k       : K для Precision@K (по умолчанию = число положительных)

    Returns
    -------
    dict с ключами: auc, ap, precision_at_k, recall_at_p95
    """
    y_true = np.array(labels, dtype=int)
    y_score = np.array(scores, dtype=float)

    n_pos = int(y_true.sum())
    if k is None:
        k = n_pos

    result: dict[str, float] = {}

    # AUC-ROC
    if len(np.unique(y_true)) < 2:
        result["auc"] = float("nan")
        result["ap"] = float("nan")
        result["precision_at_k"] = float("nan")
        result["recall_at_p95"] = float("nan")
        return result

    result["auc"] = float(roc_auc_score(y_true, y_score))
    result["ap"] = float(average_precision_score(y_true, y_score))

    # Precision@K
    top_k_idx = np.argsort(y_score)[::-1][:k]
    if k > 0:
        result["precision_at_k"] = float(y_true[top_k_idx].mean())
    else:
        result["precision_at_k"] = float("nan")

    # Recall при Precision >= 0.95
    prec, rec, thresholds = precision_recall_curve(y_true, y_score)
    recall_p95 = float("nan")
    for p, r in zip(prec, rec):
        if p >= 0.95:
            recall_p95 = float(r)
            break
    result["recall_at_p95"] = recall_p95

    return result


def compute_roc(
    labels: Sequence[int],
    scores: Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Вернуть (fpr, tpr) для ROC-кривой."""
    y_true = np.array(labels, dtype=int)
    y_score = np.array(scores, dtype=float)
    if len(np.unique(y_true)) < 2:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0])
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return fpr, tpr


def compute_pr(
    labels: Sequence[int],
    scores: Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Вернуть (recall, precision) для PR-кривой."""
    y_true = np.array(labels, dtype=int)
    y_score = np.array(scores, dtype=float)
    if len(np.unique(y_true)) < 2:
        return np.array([0.0, 1.0]), np.array([1.0, 1.0])
    prec, rec, _ = precision_recall_curve(y_true, y_score)
    return rec, prec
