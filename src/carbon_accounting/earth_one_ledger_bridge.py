"""
Earth One — Module 6 to Planetary Master Ledger Integration Bridge
Connects GASSL (Global Agricultural Stress Ledger) to the Earth One Planetary Ledger
Features: Cryptographic Tamper-Evident SHA-256 Proofs, JSON-LD Schema, and Regional Impact Aggregation
"""

from __future__ import annotations
import hashlib
import json
from dataclasses import dataclass, asdict
from datetime import date
from typing import Dict, List, Any, Optional
import numpy as np

from .carbon_ledger import LedgerEntry, AgriculturalStressLedger


@dataclass(frozen=True)
class EarthOneMasterLedgerBlock:
    """Tamper-evident cryptographically signed transaction block for the Earth One Global Ledger."""
    block_index: int
    timestamp_utc: str
    previous_block_hash: str
    block_hash: str
    module_source: str  # "Module_6_Agricultural_Stress"
    payload_version: str  # "v1.0"
    total_stress_events: int
    total_carbon_deficit_tonnes_c: float
    total_co2e_impact_tonnes: float
    mean_regional_yield_loss_pct: float
    records: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "@context": "https://earth-one.org/schema/v1/ledger.jsonld",
            "@type": "PlanetaryAgriculturalStressLedgerBlock",
            "block_index": self.block_index,
            "timestamp_utc": self.timestamp_utc,
            "previous_block_hash": self.previous_block_hash,
            "block_hash": self.block_hash,
            "module_source": self.module_source,
            "payload_version": self.payload_version,
            "aggregate_accounting": {
                "total_monitored_events": self.total_stress_events,
                "portfolio_carbon_loss_tonnes_c": round(self.total_carbon_deficit_tonnes_c, 3),
                "portfolio_co2e_loss_tonnes": round(self.total_co2e_impact_tonnes, 3),
                "portfolio_mean_yield_loss_pct": round(self.mean_regional_yield_loss_pct, 2),
            },
            "records": self.records,
        }


class EarthOneLedgerBridge:
    """
    Transforms local GASSL multi-temporal records into a cryptographically sealed block
    ready for transmission to the Earth One Global Ledger.
    """

    GENESIS_HASH = "0" * 64

    @classmethod
    def compute_sha256(cls, data_dict: Dict[str, Any]) -> str:
        """Compute deterministic SHA-256 hash of a dictionary payload."""
        serialized = json.dumps(data_dict, sort_keys=True, default=str).encode("utf-8")
        return hashlib.sha256(serialized).hexdigest()

    @classmethod
    def create_block(
        cls,
        gassl_ledger: AgriculturalStressLedger,
        block_index: int = 1,
        previous_block_hash: str = GENESIS_HASH,
    ) -> EarthOneMasterLedgerBlock:
        """
        Seal a collection of GASSL entries into an immutable Earth One Ledger Block.
        """
        raw_records = [e.to_dict() for e in gassl_ledger.entries]
        total_events = len(raw_records)

        total_c = sum(e.carbon_loss_t_c_ha for e in gassl_ledger.entries)
        total_co2e = sum(e.co2e_loss_t_ha for e in gassl_ledger.entries)
        mean_yield = float(np.mean([e.estimated_yield_loss_pct for e in gassl_ledger.entries])) if total_events > 0 else 0.0

        intermediate_payload = {
            "block_index": block_index,
            "timestamp_utc": date.today().isoformat(),
            "previous_block_hash": previous_block_hash,
            "module_source": "Module_6_Agricultural_Stress",
            "payload_version": "v1.0",
            "total_events": total_events,
            "total_c": round(total_c, 3),
            "total_co2e": round(total_co2e, 3),
            "mean_yield": round(mean_yield, 2),
            "records": raw_records,
        }

        block_hash = cls.compute_sha256(intermediate_payload)

        return EarthOneMasterLedgerBlock(
            block_index=block_index,
            timestamp_utc=date.today().isoformat(),
            previous_block_hash=previous_block_hash,
            block_hash=block_hash,
            module_source="Module_6_Agricultural_Stress",
            payload_version="v1.0",
            total_stress_events=total_events,
            total_carbon_deficit_tonnes_c=total_c,
            total_co2e_impact_tonnes=total_co2e,
            mean_regional_yield_loss_pct=mean_yield,
            records=raw_records,
        )

    @classmethod
    def export_master_block(cls, block: EarthOneMasterLedgerBlock, output_path: str) -> None:
        """Export block to JSON-LD file."""
        payload = block.to_dict()
        with open(output_path, "w") as f:
            json.dump(payload, f, indent=2)
