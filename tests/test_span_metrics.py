import unittest

from swisspii.ml.span_metrics import EntitySpan, SpanMetrics


class TestSpanMetrics(unittest.TestCase):
    def setUp(self):
        self.metrics = SpanMetrics()
        self.person = EntitySpan("PERSON", 0, 12)
        self.city = EntitySpan("CITY", 22, 30)

    def test_perfect_match(self):
        result = self.metrics.evaluate(
            [[self.person, self.city]],
            [[self.person, self.city]],
        )
        self.assertEqual(result["f1"], 1.0)

    def test_partial_span_is_wrong(self):
        result = self.metrics.evaluate(
            [[EntitySpan("PERSON", 6, 12)]],
            [[self.person]],
        )
        self.assertEqual(result["tp"], 0)
        self.assertEqual(result["fp"], 1)
        self.assertEqual(result["fn"], 1)

    def test_wrong_label(self):
        result = self.metrics.evaluate(
            [[EntitySpan("CITY", 0, 12)]],
            [[self.person]],
        )
        self.assertEqual(result["f1"], 0.0)

    def test_missing_entity(self):
        result = self.metrics.evaluate(
            [[]],
            [[self.person]],
        )
        self.assertEqual(result["recall"], 0.0)

    def test_false_positive(self):
        result = self.metrics.evaluate(
            [[self.person]],
            [[]],
        )
        self.assertEqual(result["precision"], 0.0)

    def test_evaluate_by_category(self):
        result = self.metrics.evaluate_by_category(
            [[self.person, self.city]],
            [[self.person]],
            "PERSON",
        )
        self.assertEqual(result["category"], "PERSON")
        self.assertEqual(result["f1"], 1.0)
