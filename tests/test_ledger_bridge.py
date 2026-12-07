"""
Tests for Earth One Module 6 — Master Planetary Ledger Bridge
"""

import unittest
import json
import tempfile
import os
from src.carbon_accounting.carbon_ledger import AgriculturalStressLedger
from src.carbon_accounting.earth_one_ledger_bridge import (
    EarthOneLedgerBridge,
    EarthOneMasterLedgerBlock,
)
from src.attribution.attribution_engine import AttributionVector, StressDriver
from src.carbon_accounting.uncertainty_propagator import CarbonUncertaintyBounds


class TestEarthOneLedgerBridge(unittest.TestCase):

    def setUp(self):
        self.ledger = AgriculturalStressLedger("GASSL_Local_Ledger")
        dummy_attr = AttributionVector(
            p_water=0.90, p_heat=0.10, p_compound=0.0, p_excess_water=0.0,
            p_radiation=0.0, p_biotic_nutrient=0.0, primary_driver=StressDriver.WATER_DEFICIT,
            driver_confidence=0.92,
        )
        dummy_bounds = CarbonUncertaintyBounds(
            mean_carbon_loss_t_c_ha=0.55, std_carbon_loss_t_c_ha=0.08,
            ci_90_lower_t_c_ha=0.42, ci_90_upper_t_c_ha=0.68,
            mean_co2e_loss_t_ha=2.01, ci_90_lower_co2e_t_ha=1.54,
            ci_90_upper_co2e_t_ha=2.49, relative_uncertainty_pct=14.5,
        )
        self.ledger.record_event(
            testbed_id="TB-01-US-MIDWEST",
            lat=41.175,
            lon=-96.475,
            crop_type="maize",
            event_id="EVT-001",
            onset_date="2025-07-10",
            peak_date="2025-07-18",
            relief_date="2025-07-24",
            recovery_date="2025-07-30",
            duration_days=14,
            peak_severity=0.85,
            attribution=dummy_attr,
            cumulative_gpp_deficit_g_c_m2=55.0,
            uncertainty_bounds=dummy_bounds,
            yield_loss_pct=7.5,
        )

    def test_block_creation_and_hashing(self):
        block = EarthOneLedgerBridge.create_block(self.ledger, block_index=1)
        self.assertEqual(block.block_index, 1)
        self.assertEqual(block.previous_block_hash, EarthOneLedgerBridge.GENESIS_HASH)
        self.assertEqual(len(block.block_hash), 64)  # Valid SHA-256 length
        self.assertEqual(block.total_stress_events, 1)
        self.assertAlmostEqual(block.total_carbon_deficit_tonnes_c, 0.55)

        # Check JSON-LD dict
        data = block.to_dict()
        self.assertEqual(data["@context"], "https://earth-one.org/schema/v1/ledger.jsonld")
        self.assertEqual(data["@type"], "PlanetaryAgriculturalStressLedgerBlock")
        self.assertIn("aggregate_accounting", data)

    def test_block_chaining(self):
        block1 = EarthOneLedgerBridge.create_block(self.ledger, block_index=1)
        block2 = EarthOneLedgerBridge.create_block(
            self.ledger, block_index=2, previous_block_hash=block1.block_hash
        )
        self.assertEqual(block2.previous_block_hash, block1.block_hash)
        self.assertNotEqual(block2.block_hash, block1.block_hash)

    def test_tamper_evidence(self):
        block = EarthOneLedgerBridge.create_block(self.ledger, block_index=1)
        original_hash = block.block_hash

        # Tampering with payload
        payload = block.to_dict()
        payload["aggregate_accounting"]["portfolio_carbon_loss_tonnes_c"] = 999.0

        tampered_hash = EarthOneLedgerBridge.compute_sha256(payload)
        self.assertNotEqual(original_hash, tampered_hash)


if __name__ == "__main__":
    unittest.main()
