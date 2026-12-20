from pathlib import Path

from swisspii.datasets.builder import SyntheticDatasetBuilder


def main() -> None:
    builder = SyntheticDatasetBuilder(seed=42)

    output_dir = Path("datasets")
    builder.export(output_dir)

    datasets = builder.build()

    for split, samples in datasets.items():
        print(f"{split}: {len(samples)} samples")

    print(f"Dataset exported to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
