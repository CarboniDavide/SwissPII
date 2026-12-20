from swisspii.benchmarks.generalization import GeneralizationBenchmark
from swisspii.datasets.annotation_audit import AnnotationConsistencyAuditor
from swisspii.datasets.builder import SyntheticDatasetBuilder


def main() -> None:
    auditor = AnnotationConsistencyAuditor()

    datasets = SyntheticDatasetBuilder(seed=42).build_v4()

    for split, samples in datasets.items():
        report = auditor.analyze(samples)

        print(f"\n{split}: {report['samples']} samples")
        print(f"Issues: {len(report['issues'])}")
        print(f"Counts: {report['counts']}")

    benchmark = GeneralizationBenchmark().build_v2()
    report = auditor.analyze(benchmark)

    print(f"\nChallenge: {report['samples']} samples")
    print(f"Issues: {len(report['issues'])}")
    print(f"Counts: {report['counts']}")


if __name__ == "__main__":
    main()
