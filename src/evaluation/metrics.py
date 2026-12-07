"""
Earth One — Module 6 Evaluation & Benchmarking
Core Evaluation Metrics & Retention Ratio Engine
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Tuple, List, Optional
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss


@dataclass(frozen=True)
class BenchmarkResult:
    """Quantitative performance metrics for a stress detection run."""
    regime_name: str
    num_samples: int
    positive_rate: float
    auroc: float
    auprc: float
    brier_score: float
    f1_score_optimal: float
    optimal_threshold: float

    def to_dict(self) -> Dict[str, float | str | int]:
        return {
            "regime_name": self.regime_name,
            "num_samples": self.num_samples,
            "positive_rate": round(self.positive_rate, 4),
            "auroc": round(self.auroc, 4),
            "auprc": round(self.auprc, 4),
            "brier_score": round(self.brier_score, 4),
            "f1_score_optimal": round(self.f1_score_optimal, 4),
            "optimal_threshold": round(self.optimal_threshold, 4),
        }


class EvaluatorMetrics:
    """
    Computes rigorous statistical discrimination, calibration,
    and cross-regional transfer retention metrics.
    """

    @staticmethod
    def compute_metrics(
        y_true: np.ndarray,
        y_pred_probs: np.ndarray,
        regime_name: str = "Evaluation",
    ) -> BenchmarkResult:
        """
        Compute AUROC, AUPRC, Brier score, and optimal F1 score.
        """
        y_true = np.asarray(y_true, dtype=int)
        y_probs = np.asarray(y_pred_probs, dtype=float)

        if len(np.unique(y_true)) < 2:
            raise ValueError("y_true must contain both positive and negative stress classes")

        auroc = float(roc_auc_score(y_true, y_probs))
        auprc = float(average_precision_score(y_true, y_probs))
        brier = float(brier_score_loss(y_true, y_probs))

        # Sweep thresholds for optimal F1
        best_f1 = 0.0
        best_th = 0.50
        thresholds = np.linspace(0.1, 0.9, 81)
        for th in thresholds:
            y_pred = (y_probs >= th).astype(int)
            tp = np.sum((y_pred == 1) & (y_true == 1))
            fp = np.sum((y_pred == 1) & (y_true == 0))
            fn = np.sum((y_pred == 0) & (y_true == 1))
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
            if f1 > best_f1:
                best_f1 = f1
                best_th = th

        pos_rate = float(np.mean(y_true))

        return BenchmarkResult(
            regime_name=regime_name,
            num_samples=len(y_true),
            positive_rate=pos_rate,
            auroc=auroc,
            auprc=auprc,
            brier_score=brier,
            f1_score_optimal=float(best_f1),
            optimal_threshold=float(best_th),
        )

    @staticmethod
    def compute_retention_ratio(
        in_region_auroc: float,
        zero_shot_auroc: float,
    ) -> float:
        """
        Computes Zero-Shot Retention Ratio: RR_zero = AUROC_ZeroShot / AUROC_InRegion.
        Paper 6.1 Target: RR_zero >= 0.85.
        """
        if in_region_auroc <= 0:
            return 0.0
        return float(zero_shot_auroc / in_region_auroc)
