import unittest

from swisspii.datasets.builder import SyntheticDatasetBuilder


class TestSyntheticDatasetBuilderV2(unittest.TestCase):
    def setUp(self):
        self.builder = SyntheticDatasetBuilder(seed=42)

    def test_split_sizes(self):
        datasets = self.builder.build_v2()

        self.assertEqual(len(datasets["train"]), 420)
        self.assertEqual(len(datasets["validation"]), 90)
        self.assertEqual(len(datasets["test"]), 90)

    def test_reproducibility(self):
        first = self.builder.build_v2()
        second = SyntheticDatasetBuilder(seed=42).build_v2()

        self.assertEqual(first, second)

    def test_annotations(self):
        datasets = self.builder.build_v2()

        for samples in datasets.values():
            for sample in samples:
                self.assertEqual(len(sample.entities), 2)

                for entity in sample.entities:
                    value = sample.text[entity.start : entity.end]
                    self.assertTrue(value)

    def test_no_duplicate_text_across_splits(self):
        datasets = self.builder.build_v2()

        texts = {
            split: {sample.text for sample in samples}
            for split, samples in datasets.items()
        }

        self.assertFalse(texts["train"] & texts["validation"])
        self.assertFalse(texts["train"] & texts["test"])
        self.assertFalse(texts["validation"] & texts["test"])
