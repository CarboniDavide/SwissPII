import unittest
from collections import defaultdict

from swisspii.datasets.builder import SyntheticDatasetBuilder
from swisspii.validators.swiss_validator import SwissValidator


class TestSyntheticDatasetBuilderV4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.builder = SyntheticDatasetBuilder(seed=42)
        cls.datasets = cls.builder.build_v4()

    def test_split_sizes(self):
        self.assertEqual(len(self.datasets["train"]), 723)
        self.assertEqual(len(self.datasets["validation"]), 240)
        self.assertEqual(len(self.datasets["test"]), 240)

    def test_reproducibility(self):
        self.assertEqual(
            self.datasets,
            SyntheticDatasetBuilder(seed=42).build_v4(),
        )

    def test_unique_ids(self):
        ids = [sample.id for samples in self.datasets.values() for sample in samples]
        self.assertEqual(len(ids), len(set(ids)))

    def test_no_identity_leakage(self):
        persons = {}

        for split, samples in self.datasets.items():
            persons[split] = {
                sample.text[entity.start : entity.end]
                for sample in samples
                for entity in sample.entities
                if entity.label == "PERSON"
            }

        self.assertFalse(persons["train"] & persons["validation"])
        self.assertFalse(persons["train"] & persons["test"])
        self.assertFalse(persons["validation"] & persons["test"])

    def test_synthetic_identifiers(self):
        for samples in self.datasets.values():
            for sample in samples:
                for entity in sample.entities:
                    value = sample.text[entity.start : entity.end]

                    if entity.label == "AHV_AVS":
                        self.assertTrue(SwissValidator.validate_ahv(value))

                    if entity.label == "EMAIL":
                        self.assertTrue(value.endswith("@example.invalid"))

    def test_identifiers_stable_per_person(self):
        identifiers = defaultdict(lambda: defaultdict(set))

        for samples in self.datasets.values():
            for sample in samples:
                person = next(
                    (
                        sample.text[entity.start : entity.end]
                        for entity in sample.entities
                        if entity.label == "PERSON"
                    ),
                    None,
                )

                if person is None:
                    continue

                for entity in sample.entities:
                    if entity.label in ("AHV_AVS", "EMAIL"):
                        value = sample.text[entity.start : entity.end]
                        identifiers[person][entity.label].add(value)

        for values in identifiers.values():
            for observed in values.values():
                self.assertEqual(len(observed), 1)

    def test_negative_samples(self):
        negatives = [sample for sample in self.datasets["train"] if not sample.entities]

        self.assertEqual(len(negatives), 3)
        self.assertTrue(all(sample.text.strip() for sample in negatives))

    def test_no_shared_texts(self):
        texts = {
            split: {sample.text for sample in samples}
            for split, samples in self.datasets.items()
        }

        self.assertFalse(texts["train"] & texts["validation"])
        self.assertFalse(texts["train"] & texts["test"])
        self.assertFalse(texts["validation"] & texts["test"])
