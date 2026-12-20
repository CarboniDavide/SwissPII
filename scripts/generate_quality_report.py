from pathlib import Path

from swisspii.datasets.builder import SyntheticDatasetBuilder
from swisspii.datasets.quality_report import DatasetQualityReporter


def main() -> None:
    datasets = SyntheticDatasetBuilder(seed=42).build_v3()

    reporter = DatasetQualityReporter()
    report = reporter.generate(datasets)

    output = Path("reports/dataset_quality_v3.json")
    reporter.export(report, output)

    print(f"Report generated: {output}")
    print(f"Train: {report['splits']['train']['samples']}")
    print(f"Validation: {report['splits']['validation']['samples']}")
    print(f"Test: {report['splits']['test']['samples']}")


if __name__ == "__main__":
    main()
