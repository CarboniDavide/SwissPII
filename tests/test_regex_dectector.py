import unittest

from swisspii.detectors.regex_detector import RegexDetector


class TestRegexDetector(unittest.TestCase):
    def setUp(self):
        self.detector = RegexDetector()

    def test_email(self):
        entities = self.detector.detect("test@example.com")
        self.assertEqual(len(entities), 1)
        self.assertEqual(entities[0].type, "EMAIL")

    def test_empty_text(self):
        self.assertEqual(self.detector.detect(""), [])

    def test_invalid_input(self):
        with self.assertRaises(TypeError):
            self.detector.detect(None)

    def test_offsets(self):
        text = "Email: test@example.com"
        entity = self.detector.detect(text)[0]

        self.assertEqual(
            text[entity.start : entity.end],
            entity.value,
        )

    def test_ahv_format(self):
        entities = self.detector.detect("756.1234.5678.90")
        self.assertEqual(entities[0].type, "AHV_AVS")

    def test_valid_ahv(self):
        entities = self.detector.detect("756.0000.0000.02")
        self.assertTrue(entities[0].is_valid)

    def test_invalid_ahv_checksum(self):
        entities = self.detector.detect("756.0000.0000.03")
        self.assertEqual(len(entities), 1)
        self.assertFalse(entities[0].is_valid)

    def test_email_has_no_checksum_validation(self):
        entities = self.detector.detect("test@example.com")
        self.assertIsNone(entities[0].is_valid)

    def test_ahv_without_dots(self):
        entities = self.detector.detect("7560000000002")
        self.assertTrue(entities[0].is_valid)

    def test_uid_detection(self):
        entities = self.detector.detect("UID CHE-123.456.788")
        entity = next(item for item in entities if item.type == "UID")
        self.assertTrue(entity.is_valid)

    def test_iban_detection(self):
        entities = self.detector.detect("IBAN CH93 0076 2011 6238 5295 7")
        entity = next(item for item in entities if item.type == "IBAN")
        self.assertTrue(entity.is_valid)

    def test_phone_detection(self):
        entities = self.detector.detect("Joignez-moi au +41 79 123 45 67")
        entity = next(item for item in entities if item.type == "PHONE")
        self.assertTrue(entity.is_valid)

    def test_postal_code_and_canton_detection(self):
        entities = self.detector.detect("1204 Genève, canton GE")
        types = {entity.type for entity in entities}
        self.assertIn("POSTAL_CODE", types)
        self.assertIn("CANTON", types)


if __name__ == "__main__":
    unittest.main()
