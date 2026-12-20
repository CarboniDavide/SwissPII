import unittest

from swisspii.benchmarks.generalization import GeneralizationBenchmark
from swisspii.datasets.validator import DatasetValidator


class TestGeneralizationV2(unittest.TestCase):
    def setUp(self):
        self.samples = GeneralizationBenchmark().build_v2()

    def test_sample_count(self):
        self.assertEqual(len(self.samples), 9)

    def test_language_balance(self):
        for language in ("fr", "de", "it"):
            self.assertEqual(
                sum(sample.language == language for sample in self.samples),
                3,
            )

    def test_annotations(self):
        validator = DatasetValidator()

        for sample in self.samples:
            with self.subTest(sample=sample.id):
                validator.validate_sample(sample)
