"""Pipeline za kalibraciju i izračunavanje rizika senzorskih mjerenja."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class SensorData:
    """Ulazna mjerenja jednake dužine."""

    temperature: FloatArray
    humidity: FloatArray
    pressure: FloatArray

    def __post_init__(self) -> None:
        arrays = (self.temperature, self.humidity, self.pressure)
        if any(array.ndim != 1 for array in arrays):
            raise ValueError("Svi ulazni nizovi moraju biti jednodimenzionalni.")
        if len({array.size for array in arrays}) != 1:
            raise ValueError("Svi ulazni nizovi moraju imati istu dužinu.")
        if any(not np.isfinite(array).all() for array in arrays):
            raise ValueError("Ulazni nizovi ne smiju sadržati NaN ili beskonačne vrijednosti.")

    @property
    def size(self) -> int:
        """Broj mjerenja u skupu."""

        return self.temperature.size


@dataclass(frozen=True)
class ProcessingResult:
    """Rezultati obrade za svako mjerenje."""

    apparent_temperature: FloatArray
    adjusted_pressure: FloatArray
    risk_score: FloatArray

    def summary(self) -> dict[str, float]:
        """Sažetak pogodan za provjeru rezultata velikog skupa."""

        if self.risk_score.size == 0:
            return {
                "mean_apparent_temperature": math.nan,
                "mean_adjusted_pressure": math.nan,
                "mean_risk_score": math.nan,
                "max_risk_score": math.nan,
            }
        return {
            "mean_apparent_temperature": float(np.mean(self.apparent_temperature)),
            "mean_adjusted_pressure": float(np.mean(self.adjusted_pressure)),
            "mean_risk_score": float(np.mean(self.risk_score)),
            "max_risk_score": float(np.max(self.risk_score)),
        }


def generate_sensor_data(size: int, seed: int = 42) -> SensorData:
    """Generiše ponovljiv sintetički skup realističnih senzorskih mjerenja."""

    if size < 0:
        raise ValueError("Broj mjerenja ne može biti negativan.")
    rng = np.random.default_rng(seed)
    return SensorData(
        temperature=rng.normal(loc=22.0, scale=7.0, size=size),
        humidity=rng.uniform(low=25.0, high=95.0, size=size),
        pressure=rng.normal(loc=1013.25, scale=12.0, size=size),
    )


def process_slow(data: SensorData) -> ProcessingResult:
    """Referentna implementacija sa Python petljom, namjerno spora."""

    apparent_temperature = np.empty(data.size, dtype=np.float64)
    adjusted_pressure = np.empty(data.size, dtype=np.float64)
    risk_score = np.empty(data.size, dtype=np.float64)

    for index in range(data.size):
        calibrated_temperature = data.temperature[index] * 1.04 + 0.25
        apparent = calibrated_temperature + 0.018 * data.humidity[index]
        adjusted = data.pressure[index] + 0.12 * (calibrated_temperature - 15.0)
        risk = math.sqrt(
            (apparent - 22.0) ** 2
            + 0.04 * (data.humidity[index] - 50.0) ** 2
            + 0.0025 * (adjusted - 1013.25) ** 2
        )

        apparent_temperature[index] = apparent
        adjusted_pressure[index] = adjusted
        risk_score[index] = risk

    return ProcessingResult(apparent_temperature, adjusted_pressure, risk_score)


def process_numpy(data: SensorData) -> ProcessingResult:
    """Vektorizovana NumPy implementacija bez Python petlje."""

    calibrated_temperature = data.temperature * 1.04 + 0.25
    apparent_temperature = calibrated_temperature + 0.018 * data.humidity
    adjusted_pressure = data.pressure + 0.12 * (calibrated_temperature - 15.0)
    risk_score = np.sqrt(
        np.square(apparent_temperature - 22.0)
        + 0.04 * np.square(data.humidity - 50.0)
        + 0.0025 * np.square(adjusted_pressure - 1013.25)
    )
    return ProcessingResult(apparent_temperature, adjusted_pressure, risk_score)


def process_dask(data: SensorData, chunk_size: int = 250_000) -> ProcessingResult:
    """Obrađuje nizove po blokovima pomoću Dask grafa i thread schedulera."""

    if chunk_size <= 0:
        raise ValueError("Veličina bloka mora biti pozitivan broj.")

    import dask.array as da

    temperature = da.from_array(data.temperature, chunks=chunk_size)
    humidity = da.from_array(data.humidity, chunks=chunk_size)
    pressure = da.from_array(data.pressure, chunks=chunk_size)

    calibrated_temperature = temperature * 1.04 + 0.25
    apparent_temperature = calibrated_temperature + 0.018 * humidity
    adjusted_pressure = pressure + 0.12 * (calibrated_temperature - 15.0)
    risk_score = da.sqrt(
        da.square(apparent_temperature - 22.0)
        + 0.04 * da.square(humidity - 50.0)
        + 0.0025 * da.square(adjusted_pressure - 1013.25)
    )

    apparent, adjusted, risk = da.compute(
        apparent_temperature,
        adjusted_pressure,
        risk_score,
        scheduler="threads",
    )
    return ProcessingResult(apparent, adjusted, risk)

