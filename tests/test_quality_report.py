import unittest

from swisspii.datasets.builder import SyntheticDatasetBuilder
from swisspii.datasets.quality_report import DatasetQualityReporter


class TestDatasetQualityReporter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.datasets = SyntheticDatasetBuilder(seed=42).build()
        cls.reporter = DatasetQualityReporter()
        cls.report = cls.reporter.generate(cls.datasets)

    def test_split_sizes(self):
        for split, samples in self.datasets.items():
            self.assertEqual(self.report["splits"][split]["samples"], len(samples))

    def test_no_identity_leakage(self):
        for result in self.report["leakage"].values():
            self.assertEqual(result["shared_persons"], 0)

    def test_no_text_leakage(self):
        for result in self.report["leakage"].values():
            self.assertEqual(result["shared_texts"], 0)

    def test_languages(self):
        for split in self.report["splits"].values():
            self.assertEqual(set(split["languages"]), {"fr", "de", "it", "en"})

    def test_label_counts(self):
        for split in self.report["splits"].values():
            self.assertIn("PERSON", split["labels"])
            self.assertIn("CITY", split["labels"])

    def test_multilingual_templates_are_identified(self):
        for split in self.report["splits"].values():
            self.assertIn("en-v6-address", split["templates"])
            self.assertIn("fr-v6-email", split["templates"])
            self.assertEqual(split["templates"]["unknown"], 4)
