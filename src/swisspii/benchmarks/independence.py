from swisspii.datasets.generator import DatasetSample


class BenchmarkIndependenceChecker:
    """Check exact-text overlap with training data."""

    @staticmethod
    def normalize(text: str) -> str:
        return " ".join(text.casefold().split())

    def check(
        self,
        training: list[DatasetSample],
        benchmark: list[DatasetSample],
    ) -> dict:
        training_texts = {self.normalize(sample.text) for sample in training}

        overlaps = [
            sample.id
            for sample in benchmark
            if self.normalize(sample.text) in training_texts
        ]

        return {
            "benchmark_samples": len(benchmark),
            "exact_overlaps": len(overlaps),
            "overlapping_ids": overlaps,
        }
