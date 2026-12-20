import unittest

from swisspii.benchmarks.independence import (
    BenchmarkIndependenceChecker,
)
from swisspii.datasets.generator import DatasetSample


def sample(sample_id, text):
    return DatasetSample(
        id=sample_id,
        language="it",
        text=text,
        entities=(),
    )


class TestBenchmarkIndependenceChecker(unittest.TestCase):
    def setUp(self):
        self.checker = BenchmarkIndependenceChecker()

    def test_exact_overlap(self):
        report = self.checker.check(
            [sample("train-1", "Documento ricevuto")],
            [sample("benchmark-1", "Documento ricevuto")],
        )
        self.assertEqual(report["exact_overlaps"], 1)

    def test_case_and_whitespace(self):
        report = self.checker.check(
            [sample("train-1", "Documento ricevuto")],
            [sample("benchmark-1", "  DOCUMENTO   RICEVUTO  ")],
        )
        self.assertEqual(report["exact_overlaps"], 1)

    def test_independent_text(self):
        report = self.checker.check(
            [sample("train-1", "Documento ricevuto")],
            [sample("benchmark-1", "La pratica è stata completata")],
        )
        self.assertEqual(report["exact_overlaps"], 0)
