import unittest

from swisspii.datasets.bio_encoder import BIOEncoder
from swisspii.datasets.generator import (
    DatasetEntity,
    DatasetSample,
)


class TestBIOEncoder(unittest.TestCase):
    def setUp(self):
        self.encoder = BIOEncoder()

    def test_person_and_city(self):
        text = "Marie Dupont habite à Lausanne"

        sample = DatasetSample(
            id="test-001",
            language="fr",
            text=text,
            entities=(
                DatasetEntity("PERSON", 0, 12),
                DatasetEntity("CITY", 22, 30),
            ),
        )

        result = self.encoder.encode(sample)

        self.assertEqual(
            result.tags,
            (
                "B-PERSON",
                "I-PERSON",
                "O",
                "O",
                "B-CITY",
            ),
        )

    def test_negative_sample(self):
        sample = DatasetSample(
            id="test-002",
            language="it",
            text="Il documento è pronto",
            entities=(),
        )

        result = self.encoder.encode(sample)

        self.assertEqual(
            result.tags,
            ("O", "O", "O", "O"),
        )

    def test_token_count(self):
        sample = DatasetSample(
            id="test-003",
            language="de",
            text="Anna Keller",
            entities=(DatasetEntity("PERSON", 0, 11),),
        )

        result = self.encoder.encode(sample)

        self.assertEqual(len(result.tokens), len(result.tags))

    def test_partial_token_rejected(self):
        sample = DatasetSample(
            id="test-004",
            language="fr",
            text="Lausanne",
            entities=(DatasetEntity("CITY", 0, 4),),
        )

        with self.assertRaises(ValueError):
            self.encoder.encode(sample)

    def test_city_followed_by_period(self):
        sample = DatasetSample(
            id="punctuation-001",
            language="fr",
            text="Lausanne.",
            entities=(DatasetEntity("CITY", 0, 8),),
        )

        result = self.encoder.encode(sample)

        self.assertEqual(result.tokens, ("Lausanne", "."))
        self.assertEqual(result.tags, ("B-CITY", "O"))

    def test_email_with_punctuation(self):
        text = "Email: test@example.invalid."

        sample = DatasetSample(
            id="email-001",
            language="it",
            text=text,
            entities=(DatasetEntity("EMAIL", 7, 27),),
        )

        result = self.encoder.encode(sample)

        self.assertEqual(result.tags.count("B-EMAIL"), 1)
        self.assertIn("I-EMAIL", result.tags)
        self.assertEqual(result.tags[-1], "O")

    def test_ahv_with_punctuation(self):
        text = "AVS: 756.0000.0000.02."

        sample = DatasetSample(
            id="ahv-001",
            language="it",
            text=text,
            entities=(DatasetEntity("AHV_AVS", 5, 21),),
        )

        result = self.encoder.encode(sample)

        self.assertEqual(result.tags.count("B-AHV_AVS"), 1)
        self.assertIn("I-AHV_AVS", result.tags)
        self.assertEqual(result.tags[-1], "O")
