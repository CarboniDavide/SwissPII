import unittest

from swisspii.validators.swiss_validator import SwissValidator


class TestSwissValidator(unittest.TestCase):
    def test_valid_ahv(self):
        self.assertTrue(SwissValidator.validate_ahv("756.0000.0000.02"))

    def test_valid_without_dots(self):
        self.assertTrue(SwissValidator.validate_ahv("7560000000002"))

    def test_invalid_checksum(self):
        self.assertFalse(SwissValidator.validate_ahv("756.0000.0000.03"))

    def test_invalid_prefix(self):
        self.assertFalse(SwissValidator.validate_ahv("755.0000.0000.03"))

    def test_invalid_input(self):
        self.assertFalse(SwissValidator.validate_ahv(None))

    def test_invalid_length(self):
        self.assertFalse(SwissValidator.validate_ahv("756.1234"))

    def test_invalid_characters(self):
        self.assertFalse(SwissValidator.validate_ahv("756.ABCD.0000.02"))

    def test_valid_uid(self):
        self.assertTrue(SwissValidator.validate_uid("CHE-123.456.788"))

    def test_valid_iban(self):
        self.assertTrue(SwissValidator.validate_iban("CH93 0076 2011 6238 5295 7"))

    def test_invalid_iban(self):
        self.assertFalse(SwissValidator.validate_iban("CH93 0076 2011 6238 5295 8"))

    def test_swiss_phone(self):
        self.assertTrue(SwissValidator.validate_phone("+41 79 123 45 67"))


if __name__ == "__main__":
    unittest.main()
