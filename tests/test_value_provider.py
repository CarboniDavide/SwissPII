import unittest

from swisspii.datasets.value_provider import SyntheticValueProvider
from swisspii.validators.swiss_validator import SwissValidator


class TestSyntheticValueProvider(unittest.TestCase):
    def setUp(self):
        self.provider = SyntheticValueProvider(seed=42)

    def test_reproducibility(self):
        first = self.provider.generate_ahv(10)
        second = SyntheticValueProvider(42).generate_ahv(10)
        self.assertEqual(first, second)

    def test_ahv_checksum(self):
        for index in range(100):
            value = self.provider.generate_ahv(index)
            self.assertTrue(SwissValidator.validate_ahv(value))

    def test_email_domain(self):
        email = self.provider.generate_email(5)
        self.assertTrue(email.endswith("@example.invalid"))

    def test_values(self):
        values = self.provider.generate("Marie Dupont", "Lausanne", 1)
        self.assertEqual(values["PERSON"], "Marie Dupont")
        self.assertEqual(values["CITY"], "Lausanne")
        self.assertIn("EMAIL", values)
        self.assertIn("AHV_AVS", values)

    def test_invalid_index(self):
        with self.assertRaises(ValueError):
            self.provider.generate_ahv(-1)
