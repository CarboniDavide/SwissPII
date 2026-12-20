import unittest

from swisspii.datasets.builder import SyntheticDatasetBuilder
from swisspii.datasets.quality_report import DatasetQualityReporter


class TestDatasetQualityReporter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.datasets = SyntheticDatasetBuilder(seed=42).build_v3()
        cls.reporter = DatasetQualityReporter()
        cls.report = cls.reporter.generate(cls.datasets)

    def test_split_sizes(self):
        self.assertEqual(self.report["splits"]["train"]["samples"], 360)
        self.assertEqual(self.report["splits"]["validation"]["samples"], 120)
        self.assertEqual(self.report["splits"]["test"]["samples"], 120)

    def test_no_identity_leakage(self):
        for result in self.report["leakage"].values():
            self.assertEqual(result["shared_persons"], 0)

    def test_no_text_leakage(self):
        for result in self.report["leakage"].values():
            self.assertEqual(result["shared_texts"], 0)

    def test_language_balance(self):
        for split in self.report["splits"].values():
            counts = list(split["languages"].values())
            self.assertEqual(len(set(counts)), 1)

    def test_label_counts(self):
        for split in self.report["splits"].values():
            self.assertEqual(
                split["labels"]["PERSON"],
                split["samples"],
            )
            self.assertEqual(
                split["labels"]["CITY"],
                split["samples"],
            )
