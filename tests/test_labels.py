import unittest

from swisspii.core.labels import EntityLabel


class TestEntityLabel(unittest.TestCase):
    def test_unique_values(self):
        values = [label.value for label in EntityLabel]
        self.assertEqual(len(values), len(set(values)))

    def test_string_compatibility(self):
        self.assertEqual(EntityLabel.PERSON, "PERSON")

    def test_expected_labels(self):
        self.assertIn(EntityLabel.AHV_AVS, EntityLabel)
        self.assertIn(EntityLabel.IBAN, EntityLabel)
        self.assertIn(EntityLabel.CITY, EntityLabel)

    def test_invalid_label(self):
        with self.assertRaises(ValueError):
            EntityLabel("UNKNOWN")
