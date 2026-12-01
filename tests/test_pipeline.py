import numpy as np
import pytest

from optimizacija import (
    SensorData,
    generate_sensor_data,
    process_dask,
    process_numpy,
    process_slow,
)


def assert_same_results(expected, actual) -> None:
    np.testing.assert_allclose(expected.apparent_temperature, actual.apparent_temperature)
    np.testing.assert_allclose(expected.adjusted_pressure, actual.adjusted_pressure)
    np.testing.assert_allclose(expected.risk_score, actual.risk_score)


@pytest.mark.parametrize("size", [0, 1, 127])
def test_numpy_matches_reference(size: int) -> None:
    data = generate_sensor_data(size, seed=7)
    assert_same_results(process_slow(data), process_numpy(data))


def test_dask_matches_reference_across_chunks() -> None:
    data = generate_sensor_data(1_003, seed=19)
    assert_same_results(process_slow(data), process_dask(data, chunk_size=128))


def test_generation_is_reproducible() -> None:
    first = generate_sensor_data(20, seed=11)
    second = generate_sensor_data(20, seed=11)
    np.testing.assert_array_equal(first.temperature, second.temperature)
    np.testing.assert_array_equal(first.humidity, second.humidity)
    np.testing.assert_array_equal(first.pressure, second.pressure)


def test_rejects_different_lengths() -> None:
    with pytest.raises(ValueError, match="istu dužinu"):
        SensorData(np.ones(2), np.ones(3), np.ones(2))


def test_rejects_non_finite_values() -> None:
    with pytest.raises(ValueError, match="NaN"):
        SensorData(np.array([np.nan]), np.ones(1), np.ones(1))


def test_rejects_invalid_size_and_chunk() -> None:
    with pytest.raises(ValueError, match="negativan"):
        generate_sensor_data(-1)
    with pytest.raises(ValueError, match="pozitivan"):
        process_dask(generate_sensor_data(2), chunk_size=0)


def test_summary_contains_expected_statistics() -> None:
    summary = process_numpy(generate_sensor_data(10)).summary()
    assert set(summary) == {
        "mean_apparent_temperature",
        "mean_adjusted_pressure",
        "mean_risk_score",
        "max_risk_score",
    }
    assert summary["max_risk_score"] >= summary["mean_risk_score"]

