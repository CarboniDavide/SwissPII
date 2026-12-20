import unittest

from swisspii.datasets.bio_audit import BIOAudit
from swisspii.datasets.generator import DatasetEntity, DatasetSample


class TestBIOAudit(unittest.TestCase):
    def setUp(self):
        self.audit = BIOAudit()

    def test_empty_dataset(self):
        report = self.audit.analyze({"train": []})

        self.assertEqual(report["total"]["samples"], 0)
        self.assertEqual(report["total"]["failed"], 0)

    def test_valid_sample(self):
        sample = DatasetSample(
            id="valid-001",
            language="it",
            text="Luca Bianchi",
            entities=(DatasetEntity("PERSON", 0, 12),),
        )

        report = self.audit.analyze({"train": [sample]})

        self.assertEqual(report["total"]["successful"], 1)
        self.assertEqual(report["total"]["failed"], 0)

    def test_invalid_alignment(self):
        sample = DatasetSample(
            id="invalid-001",
            language="fr",
            text="Lausanne",
            entities=(DatasetEntity("CITY", 0, 4),),
        )

        report = self.audit.analyze({"train": [sample]})

        self.assertEqual(report["total"]["failed"], 1)
        self.assertEqual(
            report["splits"]["train"]["failures"][0]["id"],
            "invalid-001",
        )

    def test_negative_sample(self):
        sample = DatasetSample(
            id="negative-001",
            language="de",
            text="Das Dokument ist bereit",
            entities=(),
        )

        report = self.audit.analyze({"test": [sample]})

        self.assertEqual(report["total"]["successful"], 1)
        self.assertEqual(report["splits"]["test"]["bio_tags"]["O"], 4)
