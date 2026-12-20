import unittest

from swisspii.core.labels import EntityLabel
from swisspii.datasets.builder import SyntheticDatasetBuilder
from swisspii.datasets.transformer_encoder import TransformerDatasetEncoder


class FastTokenizer:
    is_fast = True


class TestComprehensiveDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.datasets = SyntheticDatasetBuilder(seed=42).build_v5()

    def test_split_disjoint_persons(self):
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

    def test_expanded_labels_are_rendered(self):
        labels = {
            entity.label
            for samples in self.datasets.values()
            for sample in samples
            for entity in sample.entities
        }
        for label in (
            EntityLabel.PHONE,
            EntityLabel.UID,
            EntityLabel.IBAN,
            EntityLabel.POSTAL_CODE,
            EntityLabel.CANTON,
            EntityLabel.DATE,
            EntityLabel.STREET,
            EntityLabel.ORGANIZATION,
            EntityLabel.ADDRESS,
        ):
            self.assertIn(label, labels)

    def test_transformer_encoder_contains_expanded_bio_labels(self):
        labels = TransformerDatasetEncoder.LABELS
        for label in (
            "ADDRESS",
            "STREET",
            "POSTAL_CODE",
            "CANTON",
            "PHONE",
            "UID",
            "IBAN",
            "ORGANIZATION",
            "DATE",
        ):
            self.assertIn(f"B-{label}", labels)
            self.assertIn(f"I-{label}", labels)
