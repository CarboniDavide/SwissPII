import unittest

from swisspii.datasets.generator import DatasetEntity, DatasetSample
from swisspii.datasets.transformer_encoder import (
    TransformerDatasetEncoder,
)


class FakeTokenizer:
    is_fast = True

    def __call__(self, text, **kwargs):
        offsets = [
            (index, index + 1)
            for index, character in enumerate(text)
            if not character.isspace()
        ]

        return {
            "input_ids": [0] + list(range(1, len(offsets) + 1)) + [2],
            "attention_mask": [1] * (len(offsets) + 2),
            "offset_mapping": [(0, 0)] + offsets + [(0, 0)],
            "special_tokens_mask": [1] + [0] * len(offsets) + [1],
        }


class CrossingTokenizer:
    is_fast = True

    def __call__(self, text, **kwargs):
        return {
            "input_ids": [0, 1, 2],
            "attention_mask": [1, 1, 1],
            "offset_mapping": [(0, 0), (0, len(text)), (0, 0)],
            "special_tokens_mask": [1, 0, 1],
        }


class TestTransformerDatasetEncoder(unittest.TestCase):
    def setUp(self):
        self.encoder = TransformerDatasetEncoder(FakeTokenizer())

    def test_person_labels(self):
        sample = DatasetSample(
            id="person-001",
            language="fr",
            text="Marie Dupont",
            entities=(DatasetEntity("PERSON", 0, 12),),
        )

        result = self.encoder.encode(sample)

        self.assertEqual(result.labels[0], -100)
        self.assertEqual(result.labels[-1], -100)
        self.assertEqual(
            result.labels.count(self.encoder.label_to_id["B-PERSON"]),
            1,
        )
        self.assertIn(
            self.encoder.label_to_id["I-PERSON"],
            result.labels,
        )

    def test_email_labels(self):
        text = "test@example.invalid"

        sample = DatasetSample(
            id="email-001",
            language="it",
            text=text,
            entities=(DatasetEntity("EMAIL", 0, len(text)),),
        )

        result = self.encoder.encode(sample)

        self.assertEqual(
            result.labels.count(self.encoder.label_to_id["B-EMAIL"]),
            1,
        )

    def test_ahv_labels(self):
        text = "756.0000.0000.02"

        sample = DatasetSample(
            id="ahv-001",
            language="de",
            text=text,
            entities=(DatasetEntity("AHV_AVS", 0, len(text)),),
        )

        result = self.encoder.encode(sample)

        self.assertEqual(
            result.labels.count(self.encoder.label_to_id["B-AHV_AVS"]),
            1,
        )

    def test_negative_sample(self):
        sample = DatasetSample(
            id="negative-001",
            language="fr",
            text="Document reçu",
            entities=(),
        )

        result = self.encoder.encode(sample)

        self.assertTrue(all(label in (-100, 0) for label in result.labels))

    def test_crossing_boundary_rejected(self):
        encoder = TransformerDatasetEncoder(CrossingTokenizer())

        sample = DatasetSample(
            id="crossing-001",
            language="fr",
            text="Marie habite",
            entities=(DatasetEntity("PERSON", 0, 5),),
        )

        with self.assertRaisesRegex(ValueError, "Token crosses entity boundary"):
            encoder.encode(sample)

    def test_deterministic_encoding(self):
        sample = DatasetSample(
            id="repeat-001",
            language="it",
            text="Anna Keller",
            entities=(DatasetEntity("PERSON", 0, 11),),
        )

        self.assertEqual(
            self.encoder.encode(sample),
            self.encoder.encode(sample),
        )
