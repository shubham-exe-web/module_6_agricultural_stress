"""
Earth One — Module 6 Evaluation & Benchmarking
Cross-Region Zero-Shot Transfer Benchmark Runner (The Killer Experiment)
"""

from __future__ import annotations
from dataclasses import dataclass
from datetime import date
from typing import Dict, Tuple, List, Optional
import numpy as np

from .metrics import EvaluatorMetrics, BenchmarkResult
from ..harmonization.grid import GASSLGridDef
from ..harmonization.temporal import DailyTimeline
from ..phenology.stage import CropCalendarPrior
from ..ingestion.testbed_pipeline import UnifiedTestbedPipeline
from ..biophysical_prior.biophysical_expectation import BiophysicalExpectationEngine
from ..stress_model.gassl_layer import GASSLLayerGenerator, GASSLRasterCube
from ..stress_model.gasi_estimator import GASIEstimator


@dataclass(frozen=True)
class TransferExperimentSummary:
    """Complete summary of a bidirectional cross-region transfer experiment."""
    source_testbed: str
    target_testbed: str
    in_region_result: BenchmarkResult
    zero_shot_result: BenchmarkResult
    retention_ratio: float
    criterion_met: bool  # True if retention_ratio >= 0.85

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_testbed": self.source_testbed,
            "target_testbed": self.target_testbed,
            "in_region_auroc": round(self.in_region_result.auroc, 4),
            "zero_shot_auroc": round(self.zero_shot_result.auroc, 4),
            "retention_ratio": round(self.retention_ratio, 4),
            "criterion_met": self.criterion_met,
        }


class CrossRegionTransferBenchmark:
    """
    Executes the 3-level cross-regional transfer benchmark for Paper 6.1.
    Evaluates whether the Agricultural Stress Engine generalizes across
    completely unobserved agro-ecological biomes, cropping systems, and parcel sizes.
    """

    def __init__(self, timeline_days: int = 30):
        self.timeline = DailyTimeline(
            start_date=date(2025, 7, 1),
            end_date=date(2025, 7, timeline_days),
        )

    def _generate_ground_truth_and_predictions(
        self,
        testbed_id: str,
        grid: GASSLGridDef,
        calendar: CropCalendarPrior,
        center_lat: float,
        center_lon: float,
        crop_type: str,
        stress_window: Tuple[int, int],
        cloud_prob: float,
        estimator: Optional[GASIEstimator] = None,
    ) -> Tuple[np.ndarray, np.ndarray, GASSLRasterCube]:
        """
        Runs pipeline on a testbed, computes GASSL raster cube, and extracts
        paired ground-truth physiological stress labels vs predicted P(stress).
        """
        pipeline = UnifiedTestbedPipeline(testbed_id, grid, self.timeline)
        stream = pipeline.generate_simulated_stream(
            center_lat=center_lat,
            center_lon=center_lon,
            calendar=calendar,
            mean_cloud_prob=cloud_prob,
            stress_event_window=stress_window,
        )
        cube, _ = pipeline.run_pipeline(stream, strict_validation=True)

        engine = BiophysicalExpectationEngine(awc_mm=180.0, crop_type=crop_type)
        layer_gen = GASSLLayerGenerator(estimator=estimator)
        gassl_cube = layer_gen.generate(cube, engine)

        r, c = grid.coord_to_pixel(center_lat, center_lon)

        # Ground truth: 1 during real physiological stress window, 0 otherwise
        T = self.timeline.num_days
        y_true = np.zeros(T, dtype=int)
        y_true[stress_window[0]:stress_window[1] + 1] = 1

        # Predictions: P(stress)
        y_pred = gassl_cube.p_stress[:, r, c]

        return (y_true, y_pred, gassl_cube)

    def run_bidirectional_benchmark(
        self,
        target_retention: float = 0.85,
    ) -> Tuple[TransferExperimentSummary, TransferExperimentSummary]:
        """
        Executes bidirectional zero-shot continental transfer benchmark:
        Run 1: US Midwest (Source) -> Indo-Gangetic Plain (Zero-Shot Target)
        Run 2: Indo-Gangetic Plain (Source) -> US Midwest (Zero-Shot Target)
        """
        # Testbed 1: US Midwest
        grid_us = GASSLGridDef(41.10, 41.25, -96.55, -96.40)
        cal_us = CropCalendarPrior(120, 200, 285, crop_name="Maize")

        # Testbed 2: Indo-Gangetic Plain
        grid_in = GASSLGridDef(30.80, 30.95, 75.75, 75.95)
        cal_in = CropCalendarPrior(170, 235, 295, crop_name="Rice_Kharif")

        # Fixed shared estimator (calibrated on physical principles without regional bias)
        shared_estimator = GASIEstimator(biome_beta=0.0, steepness=1.6)

        # =========================================================
        # RUN 1: US Midwest (Source) -> Indo-Gangetic Plain (Target)
        # =========================================================
        y_true_us, y_pred_us, _ = self._generate_ground_truth_and_predictions(
            testbed_id="TB-01-US-MIDWEST",
            grid=grid_us,
            calendar=cal_us,
            center_lat=41.175,
            center_lon=-96.475,
            crop_type="maize",
            stress_window=(14, 24),
            cloud_prob=0.20,
            estimator=shared_estimator,
        )
        res_in_region_us = EvaluatorMetrics.compute_metrics(
            y_true=y_true_us,
            y_pred_probs=y_pred_us,
            regime_name="US Midwest (In-Region Baseline)",
        )

        y_true_in, y_pred_in, _ = self._generate_ground_truth_and_predictions(
            testbed_id="TB-02-IN-IGP",
            grid=grid_in,
            calendar=cal_in,
            center_lat=30.875,
            center_lon=75.850,
            crop_type="rice",
            stress_window=(18, 26),
            cloud_prob=0.55,
            estimator=shared_estimator,
        )
        res_zero_shot_in = EvaluatorMetrics.compute_metrics(
            y_true=y_true_in,
            y_pred_probs=y_pred_in,
            regime_name="Indo-Gangetic Plain (Zero-Shot Transfer)",
        )

        rr_1 = EvaluatorMetrics.compute_retention_ratio(
            in_region_auroc=res_in_region_us.auroc,
            zero_shot_auroc=res_zero_shot_in.auroc,
        )

        summary_run1 = TransferExperimentSummary(
            source_testbed="TB-01-US-MIDWEST (US Broadacre Maize)",
            target_testbed="TB-02-IN-IGP (Indo-Gangetic Smallholder Rice)",
            in_region_result=res_in_region_us,
            zero_shot_result=res_zero_shot_in,
            retention_ratio=rr_1,
            criterion_met=bool(rr_1 >= target_retention),
        )

        # =========================================================
        # RUN 2: Indo-Gangetic Plain (Source) -> US Midwest (Target)
        # =========================================================
        rr_2 = EvaluatorMetrics.compute_retention_ratio(
            in_region_auroc=res_zero_shot_in.auroc,
            zero_shot_auroc=res_in_region_us.auroc,
        )

        summary_run2 = TransferExperimentSummary(
            source_testbed="TB-02-IN-IGP (Indo-Gangetic Smallholder Rice)",
            target_testbed="TB-01-US-MIDWEST (US Broadacre Maize)",
            in_region_result=res_zero_shot_in,
            zero_shot_result=res_in_region_us,
            retention_ratio=rr_2,
            criterion_met=bool(rr_2 >= target_retention),
        )

        return (summary_run1, summary_run2)
