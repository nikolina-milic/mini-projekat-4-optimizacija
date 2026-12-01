"""Pokreće profilisanje i benchmark, pa čuva tabelu i grafikon."""

from __future__ import annotations

import argparse
import cProfile
import csv
import pstats
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from optimizacija import (
    ProcessingResult,
    generate_sensor_data,
    process_dask,
    process_numpy,
    process_slow,
)


@dataclass(frozen=True)
class BenchmarkRow:
    size: int
    slow_seconds: float
    numpy_seconds: float
    dask_seconds: float

    @property
    def numpy_speedup(self) -> float:
        return self.slow_seconds / self.numpy_seconds

    @property
    def dask_speedup(self) -> float:
        return self.slow_seconds / self.dask_seconds


def timed(function: Callable[[], ProcessingResult], repeats: int) -> tuple[float, ProcessingResult]:
    """Vraća najbolje vrijeme i pripadajući rezultat."""

    best_time = float("inf")
    best_result: ProcessingResult | None = None
    for _ in range(repeats):
        started = time.perf_counter()
        result = function()
        elapsed = time.perf_counter() - started
        if elapsed < best_time:
            best_time = elapsed
            best_result = result
    assert best_result is not None
    return best_time, best_result


def assert_same(reference: ProcessingResult, candidate: ProcessingResult) -> None:
    """Prekida benchmark ako optimizacija promijeni rezultat."""

    for expected, actual in zip(
        (
            reference.apparent_temperature,
            reference.adjusted_pressure,
            reference.risk_score,
        ),
        (
            candidate.apparent_temperature,
            candidate.adjusted_pressure,
            candidate.risk_score,
        ),
        strict=True,
    ):
        np.testing.assert_allclose(expected, actual, rtol=1e-12, atol=1e-12)


def profile_slow(output_dir: Path, size: int = 200_000) -> None:
    data = generate_sensor_data(size)
    profiler = cProfile.Profile()
    profiler.enable()
    process_slow(data)
    profiler.disable()
    profiler.dump_stats(output_dir / "profile.prof")
    with (output_dir / "profile.txt").open("w", encoding="utf-8") as stream:
        stats = pstats.Stats(profiler, stream=stream).strip_dirs().sort_stats("cumulative")
        stats.print_stats(15)


def run_benchmarks(sizes: list[int], chunk_size: int) -> list[BenchmarkRow]:
    rows: list[BenchmarkRow] = []
    for size in sizes:
        data = generate_sensor_data(size)
        slow_seconds, slow_result = timed(lambda data=data: process_slow(data), repeats=1)
        numpy_seconds, numpy_result = timed(lambda data=data: process_numpy(data), repeats=3)
        dask_seconds, dask_result = timed(
            lambda data=data: process_dask(data, chunk_size=chunk_size), repeats=2
        )
        assert_same(slow_result, numpy_result)
        assert_same(slow_result, dask_result)
        rows.append(BenchmarkRow(size, slow_seconds, numpy_seconds, dask_seconds))
        print(
            f"{size:>10,} redova | NumPy {rows[-1].numpy_speedup:>7.1f}x | "
            f"Dask {rows[-1].dask_speedup:>7.1f}x"
        )
    return rows


def save_csv(rows: list[BenchmarkRow], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["broj_redova", "sporo_s", "numpy_s", "dask_s", "numpy_ubrzanje", "dask_ubrzanje"]
        )
        for row in rows:
            writer.writerow(
                [
                    row.size,
                    f"{row.slow_seconds:.6f}",
                    f"{row.numpy_seconds:.6f}",
                    f"{row.dask_seconds:.6f}",
                    f"{row.numpy_speedup:.2f}",
                    f"{row.dask_speedup:.2f}",
                ]
            )


def save_plot(rows: list[BenchmarkRow], path: Path) -> None:
    sizes = [row.size for row in rows]
    fig, axis = plt.subplots(figsize=(9, 5.5))
    axis.plot(sizes, [row.numpy_speedup for row in rows], "o-", linewidth=2, label="NumPy")
    axis.plot(sizes, [row.dask_speedup for row in rows], "s-", linewidth=2, label="Dask")
    axis.axhline(5, color="#c45100", linestyle="--", linewidth=1.5, label="cilj: 5x")
    axis.set_xscale("log")
    axis.set_xlabel("Broj mjerenja (log skala)")
    axis.set_ylabel("Ubrzanje u odnosu na Python petlju")
    axis.set_title("Ubrzanje obrade senzorskih podataka")
    axis.grid(True, alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sizes", nargs="+", type=int, default=[25_000, 100_000, 500_000, 2_000_000]
    )
    parser.add_argument("--chunk-size", type=int, default=250_000)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    if any(size <= 0 for size in args.sizes):
        parser.error("Sve veličine skupa moraju biti pozitivne.")

    args.output.mkdir(parents=True, exist_ok=True)
    profile_slow(args.output)
    rows = run_benchmarks(args.sizes, args.chunk_size)
    save_csv(rows, args.output / "benchmark.csv")
    save_plot(rows, args.output / "ubrzanje.png")
    print(f"\nRezultati su sačuvani u: {args.output.resolve()}")


if __name__ == "__main__":
    main()

