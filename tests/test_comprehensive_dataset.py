import unittest

from swisspii.datasets.transformer_encoder import TransformerDatasetEncoder


class TestComprehensiveDataset(unittest.TestCase):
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
