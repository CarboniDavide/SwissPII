import unittest

from swisspii.core.engine import PIIEngine
from swisspii.core.entities import PIIEntity
from swisspii.detectors.base import BaseDetector
from swisspii.detectors.regex_detector import RegexDetector


class EmptyDetector(BaseDetector):
    def detect(self, text: str):
        return []


class TestPIIEngine(unittest.TestCase):
    def setUp(self):
        self.engine = PIIEngine([RegexDetector()])

    def test_email_detection(self):
        entities = self.engine.detect("test@example.com")
        self.assertEqual(len(entities), 1)
        self.assertEqual(entities[0].type, "EMAIL")

    def test_multiple_entities(self):
        text = "test@example.com 756.0000.0000.02"
        entities = self.engine.detect(text)

        self.assertEqual(len(entities), 2)
        self.assertEqual(
            [entity.type for entity in entities],
            ["EMAIL", "AHV_AVS"],
        )

    def test_empty_text(self):
        self.assertEqual(self.engine.detect(""), [])

    def test_empty_detectors(self):
        with self.assertRaises(ValueError):
            PIIEngine([])

    def test_invalid_detector(self):
        with self.assertRaises(TypeError):
            PIIEngine([object()])

    def test_invalid_text(self):
        with self.assertRaises(TypeError):
            self.engine.detect(None)

    def test_multiple_detectors(self):
        engine = PIIEngine(
            [
                EmptyDetector(),
                RegexDetector(),
            ]
        )

        entities = engine.detect("test@example.com")
        self.assertEqual(len(entities), 1)

    def test_overlap_resolution_is_opt_in(self):
        class OverlapDetector(BaseDetector):
            def detect(self, text):
                return [
                    PIIEntity("EMAIL", "test@example.com", 0, 16),
                    PIIEntity("PERSON", "test", 0, 4),
                ]

        engine = PIIEngine([OverlapDetector()], resolve_overlaps=True)
        entities = engine.detect("test@example.com")
        self.assertEqual(len(entities), 1)
        self.assertEqual(entities[0].type, "EMAIL")


if __name__ == "__main__":
    unittest.main()
