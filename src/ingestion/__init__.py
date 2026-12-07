"""
Earth One — Module 6 Sensor Ingestion Adapters
Transforms heterogeneous Earth observation and environmental data streams into
canonical ObservationRecords conforming to Data Contract v0.1.
"""

from .base_adapter import BaseSensorAdapter
from .sentinel2_adapter import Sentinel2Adapter
from .sentinel1_adapter import Sentinel1SARAdapter
from .thermal_adapter import ThermalLSTAdapter
from .era5_adapter import ERA5LandAdapter
from .context_adapter import ContextAdapter

__all__ = [
    "BaseSensorAdapter",
    "Sentinel2Adapter",
    "Sentinel1SARAdapter",
    "ThermalLSTAdapter",
    "ERA5LandAdapter",
    "ContextAdapter",
]
