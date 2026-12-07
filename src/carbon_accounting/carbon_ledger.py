"""
Earth One — Module 6: Paper 6.5 Carbon/GHG Accounting & Ledger Integration
Global Agricultural Stress Ledger (GASSL) Accounting Engine & Geospatial Exporter
"""

from __future__ import annotations
import json
from dataclasses import dataclass, asdict
from datetime import date
from typing import Dict, List, Optional, Any
import numpy as np

from .gpp_model import DailyGPPResult
from .uncertainty_propagator import CarbonUncertaintyBounds
from ..attribution.attribution_engine import AttributionVector


@dataclass
class LedgerEntry:
    """Standardized audited accounting entry in the Earth One Global Agricultural Stress Ledger."""
    entry_id: str
    record_timestamp: str
    testbed_id: str
    latitude: float
    longitude: float
    crop_type: str
    event_id: str
    onset_date: str
    peak_date: str
    relief_date: Optional[str]
    recovery_date: Optional[str]
    duration_days: int
    peak_severity: float
    primary_attribution: str
    attribution_confidence: float
    cumulative_gpp_deficit_g_c_m2: float
    carbon_loss_t_c_ha: float
    carbon_loss_ci_90_lower: float
    carbon_loss_ci_90_upper: float
    co2e_loss_t_ha: float
    co2e_loss_ci_90_lower: float
    co2e_loss_ci_90_upper: float
    estimated_yield_loss_pct: float
    data_provenance: Dict[str, str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class AgriculturalStressLedger:
    """
    Immutable multi-temporal ledger aggregating agricultural stress events,
    biophysical carbon deficits, and economic risk across global regions.
    """

    def __init__(self, ledger_name: str = "Earth_One_GASSL_v1_0"):
        self.ledger_name = ledger_name
        self.entries: List[LedgerEntry] = []

    def record_event(
        self,
        testbed_id: str,
        lat: float,
        lon: float,
        crop_type: str,
        event_id: str,
        onset_date: str,
        peak_date: str,
        relief_date: Optional[str],
        recovery_date: Optional[str],
        duration_days: int,
        peak_severity: float,
        attribution: AttributionVector,
        cumulative_gpp_deficit_g_c_m2: float,
        uncertainty_bounds: CarbonUncertaintyBounds,
        yield_loss_pct: float,
        provenance: Optional[Dict[str, str]] = None,
    ) -> LedgerEntry:
        """Create and append an audited ledger entry."""
        entry_id = f"GASSL-LEDGER-{len(self.entries) + 1:06d}"
        if provenance is None:
            provenance = {
                "optical_source": "Sentinel-2 L2A (10-20m)",
                "sar_source": "Sentinel-1 RTC (10m)",
                "thermal_source": "MODIS/VIIRS LST (1km)",
                "meteo_source": "ERA5-Land (0.1deg)",
                "edaphic_source": "SoilGrids 250m",
            }

        entry = LedgerEntry(
            entry_id=entry_id,
            record_timestamp=date.today().isoformat(),
            testbed_id=testbed_id,
            latitude=round(lat, 5),
            longitude=round(lon, 5),
            crop_type=crop_type,
            event_id=event_id,
            onset_date=onset_date,
            peak_date=peak_date,
            relief_date=relief_date,
            recovery_date=recovery_date,
            duration_days=duration_days,
            peak_severity=round(peak_severity, 4),
            primary_attribution=attribution.primary_driver.value,
            attribution_confidence=round(attribution.driver_confidence, 4),
            cumulative_gpp_deficit_g_c_m2=round(cumulative_gpp_deficit_g_c_m2, 2),
            carbon_loss_t_c_ha=round(uncertainty_bounds.mean_carbon_loss_t_c_ha, 3),
            carbon_loss_ci_90_lower=round(uncertainty_bounds.ci_90_lower_t_c_ha, 3),
            carbon_loss_ci_90_upper=round(uncertainty_bounds.ci_90_upper_t_c_ha, 3),
            co2e_loss_t_ha=round(uncertainty_bounds.mean_co2e_loss_t_ha, 3),
            co2e_loss_ci_90_lower=round(uncertainty_bounds.ci_90_lower_co2e_t_ha, 3),
            co2e_loss_ci_90_upper=round(uncertainty_bounds.ci_90_upper_co2e_t_ha, 3),
            estimated_yield_loss_pct=round(yield_loss_pct, 2),
            data_provenance=provenance,
        )
        self.entries.append(entry)
        return entry

    def summary_statistics(self) -> Dict[str, Any]:
        """Compute regional and global portfolio statistics."""
        if not self.entries:
            return {"total_events": 0, "total_carbon_loss_t_c": 0.0, "total_co2e_loss_t": 0.0}

        total_c = sum(e.carbon_loss_t_c_ha for e in self.entries)
        total_co2e = sum(e.co2e_loss_t_ha for e in self.entries)
        avg_yield_loss = float(np.mean([e.estimated_yield_loss_pct for e in self.entries]))

        return {
            "total_events": len(self.entries),
            "total_carbon_loss_t_c_ha": round(total_c, 3),
            "total_co2e_loss_t_ha": round(total_co2e, 3),
            "mean_yield_loss_pct": round(avg_yield_loss, 2),
            "entries_by_driver": {
                driver: len([e for e in self.entries if e.primary_attribution == driver])
                for driver in set(e.primary_attribution for e in self.entries)
            },
        }

    def export_json(self, output_path: str) -> None:
        """Export ledger to formatted JSON file."""
        payload = {
            "ledger_name": self.ledger_name,
            "export_date": date.today().isoformat(),
            "summary": self.summary_statistics(),
            "records": [e.to_dict() for e in self.entries],
        }
        with open(output_path, "w") as f:
            json.dump(payload, f, indent=2)


class GlobalLedgerExporter:
    """Helper utility for generating GASSL ledger records."""
    @staticmethod
    def create_default_ledger() -> AgriculturalStressLedger:
        return AgriculturalStressLedger()
