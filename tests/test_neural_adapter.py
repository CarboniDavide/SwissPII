import unittest

from swisspii.core.engine import PIIEngine
from swisspii.detectors.neural_adapter import NeuralDetectorAdapter
from swisspii.ml.span_metrics import EntitySpan


class FakeNeuralDetector:
    def detect(self, text):
        return [
            EntitySpan("PERSON", 0, 12),
            EntitySpan("CITY", 22, 30),
        ]


class InvalidNeuralDetector:
    def detect(self, text):
        return [EntitySpan("PERSON", 0, len(text) + 1)]


class TestNeuralDetectorAdapter(unittest.TestCase):
    def setUp(self):
        self.text = "Marie Dupont habite à Lausanne."
        self.adapter = NeuralDetectorAdapter(FakeNeuralDetector())

    def test_entity_conversion(self):
        entities = self.adapter.detect(self.text)

        self.assertEqual(len(entities), 2)
        self.assertEqual(entities[0].type, "PERSON")
        self.assertEqual(entities[0].value, "Marie Dupont")
        self.assertEqual(entities[1].type, "CITY")
        self.assertEqual(entities[1].value, "Lausanne")

    def test_offsets_preserved(self):
        entities = self.adapter.detect(self.text)

        self.assertEqual(
            (entities[0].start, entities[0].end),
            (0, 12),
        )

    def test_engine_integration(self):
        engine = PIIEngine([self.adapter])
        entities = engine.detect(self.text)

        self.assertEqual(len(entities), 2)
        self.assertEqual(entities[0].type, "PERSON")

    def test_invalid_span_rejected(self):
        adapter = NeuralDetectorAdapter(InvalidNeuralDetector())

        with self.assertRaises(ValueError):
            adapter.detect(self.text)

    def test_invalid_text_rejected(self):
        with self.assertRaises(TypeError):
            self.adapter.detect(None)
