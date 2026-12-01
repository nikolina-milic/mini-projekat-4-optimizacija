"""Obrada senzorskih podataka: spora, NumPy i Dask implementacija."""

from .pipeline import (
    ProcessingResult,
    SensorData,
    generate_sensor_data,
    process_dask,
    process_numpy,
    process_slow,
)

__all__ = [
    "ProcessingResult",
    "SensorData",
    "generate_sensor_data",
    "process_dask",
    "process_numpy",
    "process_slow",
]

