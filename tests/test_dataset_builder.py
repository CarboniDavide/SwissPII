import unittest

from swisspii.datasets.builder import SyntheticDatasetBuilder


class TestSyntheticDatasetBuilder(unittest.TestCase):
    def setUp(self):
        self.builder = SyntheticDatasetBuilder(seed=42)

    def test_expected_split_sizes(self):
        datasets = self.builder.build()

        self.assertEqual(len(datasets["train"]), 210)
        self.assertEqual(len(datasets["validation"]), 45)
        self.assertEqual(len(datasets["test"]), 45)

    def test_reproducibility(self):
        first = self.builder.build()
        second = SyntheticDatasetBuilder(seed=42).build()

        self.assertEqual(first, second)

    def test_unique_ids(self):
        datasets = self.builder.build()

        ids = [sample.id for samples in datasets.values() for sample in samples]

        self.assertEqual(len(ids), len(set(ids)))

    def test_no_duplicate_text_across_splits(self):
        datasets = self.builder.build()

        texts = {
            split: {sample.text for sample in samples}
            for split, samples in datasets.items()
        }

        self.assertFalse(texts["train"] & texts["validation"])
        self.assertFalse(texts["train"] & texts["test"])
        self.assertFalse(texts["validation"] & texts["test"])

    def test_language_balance(self):
        datasets = self.builder.build()

        for samples in datasets.values():
            counts = {
                language: sum(sample.language == language for sample in samples)
                for language in self.builder.LANGUAGES
            }

            self.assertEqual(len(set(counts.values())), 1)
