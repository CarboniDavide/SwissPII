import unittest

from swisspii.ml.span_decoder import SpanDecoder
from swisspii.ml.span_metrics import EntitySpan


class TestSpanDecoder(unittest.TestCase):
    def setUp(self):
        self.decoder = SpanDecoder(
            (
                "O",
                "B-PERSON",
                "I-PERSON",
                "B-CITY",
                "I-CITY",
            )
        )

    def test_multi_subword_entity(self):
        result = self.decoder.decode(
            label_ids=[-100, 3, 4, 4, 0, -100],
            offsets=[
                (0, 0),
                (22, 24),
                (24, 28),
                (28, 30),
                (30, 31),
                (0, 0),
            ],
            special_mask=[1, 0, 0, 0, 0, 1],
        )

        self.assertEqual(
            result,
            [EntitySpan("CITY", 22, 30)],
        )

    def test_special_tokens_ignored(self):
        result = self.decoder.decode(
            label_ids=[-100, 1, 2, -100],
            offsets=[(0, 0), (0, 5), (6, 12), (0, 0)],
            special_mask=[1, 0, 0, 1],
        )

        self.assertEqual(
            result,
            [EntitySpan("PERSON", 0, 12)],
        )

    def test_invalid_i_transition(self):
        with self.assertRaises(ValueError):
            self.decoder.decode(
                label_ids=[2],
                offsets=[(0, 5)],
                special_mask=[0],
            )

    def test_adjacent_entities(self):
        result = self.decoder.decode(
            label_ids=[1, 3],
            offsets=[(0, 5), (6, 14)],
            special_mask=[0, 0],
        )

        self.assertEqual(
            result,
            [
                EntitySpan("PERSON", 0, 5),
                EntitySpan("CITY", 6, 14),
            ],
        )

    def test_invalid_lengths(self):
        with self.assertRaises(ValueError):
            self.decoder.decode(
                label_ids=[1, 2],
                offsets=[(0, 5)],
                special_mask=[0, 0],
            )

    def test_invalid_offsets(self):
        with self.assertRaises(ValueError):
            self.decoder.decode(
                label_ids=[1],
                offsets=[(5, 3)],
                special_mask=[0],
            )

    def test_non_strict_invalid_transition_is_reported(self):
        decoder = SpanDecoder(
            ("O", "B-PERSON", "I-PERSON", "B-CITY", "I-CITY"),
            strict=False,
        )
        result = decoder.decode(
            label_ids=[2],
            offsets=[(0, 5)],
            special_mask=[0],
        )
        self.assertEqual(result, [])
        self.assertEqual(len(decoder.invalid_transitions), 1)
