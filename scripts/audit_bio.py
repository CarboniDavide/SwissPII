import json
from pathlib import Path

from swisspii.datasets.bio_audit import BIOAudit
from swisspii.datasets.builder import SyntheticDatasetBuilder


def main() -> None:
    datasets = SyntheticDatasetBuilder(seed=42).build_v4()

    report = BIOAudit().analyze(datasets)

    output = Path("reports/bio_audit_v4.json")
    output.parent.mkdir(parents=True, exist_ok=True)

    output.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    for split, result in report["splits"].items():
        print(f"{split}: {result['successful']} successful, {result['failed']} failed")

    print(f"Total: {report['total']}")
    print(f"Report: {output}")


if __name__ == "__main__":
    main()
