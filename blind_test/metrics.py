"""Metrics computation for blind test."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


def compute_metrics(
    labels: List[int],
    scores: List[float],
    k: int = 24,
    avg_llt_time: float = 1.0,
    approach_time: float = 0.0,
) -> Dict:
    """Compute AUC-ROC, AP, Precision@K, Recall@P=0.95, timing."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    y = np.array(labels, dtype=int)
    s = np.array(scores, dtype=float)

    # Handle edge cases
    if y.sum() == 0 or y.sum() == len(y):
        auc = 0.5
        ap = float(y.mean())
    else:
        try:
            auc = float(roc_auc_score(y, s))
        except Exception:
            auc = 0.5
        try:
            ap = float(average_precision_score(y, s))
        except Exception:
            ap = 0.0

    # Precision@K
    top_k_idx = np.argsort(s)[::-1][:k]
    prec_at_k = float(y[top_k_idx].mean()) if k > 0 else 0.0

    # Recall @ Precision=0.95
    recall_at_p95 = _recall_at_precision(y, s, target_precision=0.95)

    speedup = avg_llt_time / (approach_time + 1e-12) if approach_time > 0 else 0.0

    return {
        "AUC": round(auc, 4),
        "AP": round(ap, 4),
        f"P@{k}": round(prec_at_k, 4),
        "Recall@P=0.95": round(recall_at_p95, 4),
        "avg_time_ms": round(approach_time * 1000, 4),
        "speedup_vs_llt": round(speedup, 2),
    }


def _recall_at_precision(
    y: np.ndarray, s: np.ndarray, target_precision: float = 0.95
) -> float:
    """Recall when precision >= target_precision."""
    from sklearn.metrics import precision_recall_curve

    prec, rec, _ = precision_recall_curve(y, s)
    mask = prec >= target_precision
    if not mask.any():
        return 0.0
    return float(rec[mask].max())


def save_metrics(rows: List[Dict], path: Path):
    """Save metrics CSV sorted by AUC descending."""
    rows_sorted = sorted(rows, key=lambda r: r.get("AUC", 0), reverse=True)
    if not rows_sorted:
        return
    fieldnames = ["approach"] + [k for k in rows_sorted[0] if k != "approach"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_sorted)


def plot_curves(labels: List[int], scores_list: List[tuple], output_path: Path):
    """Plot ROC and PR curves."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import auc, precision_recall_curve, roc_curve

        y = np.array(labels, dtype=int)
        if y.sum() == 0 or y.sum() == len(y):
            return

        fig1, ax1 = plt.subplots(figsize=(7, 6))
        fig2, ax2 = plt.subplots(figsize=(7, 6))

        for name, sc in scores_list:
            s = np.array(sc, dtype=float)
            try:
                fpr, tpr, _ = roc_curve(y, s)
                roc_auc = auc(fpr, tpr)
                ax1.plot(fpr, tpr, label=f"{name} (AUC={roc_auc:.3f})")
            except Exception:
                pass
            try:
                prec, rec, _ = precision_recall_curve(y, s)
                ap = auc(rec, prec)
                ax2.plot(rec, prec, label=f"{name} (AP={ap:.3f})")
            except Exception:
                pass

        ax1.plot([0, 1], [0, 1], "k--", label="Random")
        ax1.set_xlabel("FPR")
        ax1.set_ylabel("TPR")
        ax1.set_title("ROC Curves")
        ax1.legend(fontsize=7, loc="lower right")
        fig1.tight_layout()
        fig1.savefig(output_path / "roc_curves.png", dpi=100)
        plt.close(fig1)

        ax2.set_xlabel("Recall")
        ax2.set_ylabel("Precision")
        ax2.set_title("Precision-Recall Curves")
        ax2.legend(fontsize=7, loc="upper right")
        fig2.tight_layout()
        fig2.savefig(output_path / "pr_curves.png", dpi=100)
        plt.close(fig2)
    except Exception as e:
        print(f"Warning: could not generate plots: {e}")
