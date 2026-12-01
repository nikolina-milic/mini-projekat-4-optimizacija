"""Mali primjer pokretanja pipeline-a."""

from .pipeline import generate_sensor_data, process_numpy


def main() -> None:
    data = generate_sensor_data(100_000)
    result = process_numpy(data)
    print("Sažetak obrade 100.000 mjerenja:")
    for name, value in result.summary().items():
        print(f"  {name}: {value:.4f}")


if __name__ == "__main__":
    main()

