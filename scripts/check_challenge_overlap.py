from swisspii.benchmarks.generalization import GeneralizationBenchmark
from swisspii.benchmarks.independence import BenchmarkIndependenceChecker
from swisspii.datasets.builder import SyntheticDatasetBuilder


def main() -> None:
    training = SyntheticDatasetBuilder(seed=42).build_v4()["train"]
    benchmark = GeneralizationBenchmark().build_v2()

    report = BenchmarkIndependenceChecker().check(
        training,
        benchmark,
    )

    print(f"Benchmark samples: {report['benchmark_samples']}")
    print(f"Exact overlaps: {report['exact_overlaps']}")
    print(f"Overlapping IDs: {report['overlapping_ids']}")

    if report["exact_overlaps"]:
        raise ValueError("Benchmark overlaps with training")


if __name__ == "__main__":
    main()
