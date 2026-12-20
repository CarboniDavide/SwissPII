import unittest

from swisspii.datasets.annotation_audit import AnnotationConsistencyAuditor
from swisspii.datasets.generator import DatasetEntity, DatasetSample


class TestAnnotationConsistencyAuditor(unittest.TestCase):
    def setUp(self):
        self.auditor = AnnotationConsistencyAuditor()

    def test_valid_email(self):
        text = "Contatto: test@example.invalid"
        start = text.index("test@example.invalid")

        sample = DatasetSample(
            id="valid-email",
            language="it",
            text=text,
            entities=(DatasetEntity("EMAIL", start, len(text)),),
        )

        report = self.auditor.analyze([sample])
        self.assertEqual(report["counts"], {})

    def test_unannotated_email(self):
        sample = DatasetSample(
            id="missing-email",
            language="fr",
            text="Contact: test@example.invalid",
            entities=(),
        )

        report = self.auditor.analyze([sample])

        self.assertEqual(
            report["counts"]["UNANNOTATED_EMAIL"],
            1,
        )

    def test_invalid_email_span(self):
        sample = DatasetSample(
            id="partial-email",
            language="de",
            text="test@example.invalid",
            entities=(DatasetEntity("EMAIL", 0, 4),),
        )

        report = self.auditor.analyze([sample])

        self.assertEqual(
            report["counts"]["INVALID_EMAIL_SPAN"],
            1,
        )

    def test_person_contains_email(self):
        sample = DatasetSample(
            id="person-email",
            language="it",
            text="test@example.invalid",
            entities=(DatasetEntity("PERSON", 0, 20),),
        )

        report = self.auditor.analyze([sample])

        self.assertEqual(
            report["counts"]["PERSON_CONTAINS_EMAIL"],
            1,
        )
