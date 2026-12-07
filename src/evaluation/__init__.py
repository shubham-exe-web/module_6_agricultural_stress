"""
Earth One — Module 6 Evaluation & Benchmarking Package
Zero-shot cross-continental transfer evaluation, AUROC/AUPRC metrics,
and Retention Ratio computation.
"""

from .metrics import EvaluatorMetrics, BenchmarkResult
from .benchmark_runner import CrossRegionTransferBenchmark

__all__ = [
    "EvaluatorMetrics",
    "BenchmarkResult",
    "CrossRegionTransferBenchmark",
]
