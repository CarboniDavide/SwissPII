import unittest

from swisspii.datasets.builder import SyntheticDatasetBuilder


class TestSyntheticDatasetBuilderV3(unittest.TestCase):
    def setUp(self):
        self.builder = SyntheticDatasetBuilder(seed=42)

    def test_split_sizes(self):
        datasets = self.builder.build_v3()

        self.assertEqual(len(datasets["train"]), 360)
        self.assertEqual(len(datasets["validation"]), 120)
        self.assertEqual(len(datasets["test"]), 120)

    def test_reproducibility(self):
        first = self.builder.build_v3()
        second = SyntheticDatasetBuilder(seed=42).build_v3()

        self.assertEqual(first, second)

    def test_no_identity_leakage(self):
        datasets = self.builder.build_v3()

        identities = {}

        for split, samples in datasets.items():
            identities[split] = {
                sample.text[entity.start : entity.end]
                for sample in samples
                for entity in sample.entities
                if entity.label == "PERSON"
            }

        self.assertFalse(identities["train"] & identities["validation"])
        self.assertFalse(identities["train"] & identities["test"])
        self.assertFalse(identities["validation"] & identities["test"])

    def test_unique_ids(self):
        datasets = self.builder.build_v3()

        ids = [sample.id for samples in datasets.values() for sample in samples]

        self.assertEqual(len(ids), len(set(ids)))

    def test_annotation_offsets(self):
        datasets = self.builder.build_v3()

        for samples in datasets.values():
            for sample in samples:
                for entity in sample.entities:
                    value = sample.text[entity.start : entity.end]
                    self.assertTrue(value)
