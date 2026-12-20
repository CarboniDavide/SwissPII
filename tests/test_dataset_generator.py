import unittest

from swisspii.datasets.generator import DatasetGenerator


class TestDatasetGenerator(unittest.TestCase):
    def setUp(self):
        self.generator = DatasetGenerator()

    def test_supported_languages(self):
        for language in ("fr", "de", "it"):
            with self.subTest(language=language):
                sample = self.generator.generate(
                    language,
                    "Marie Dupont",
                    "Lausanne",
                )
                self.assertEqual(sample.language, language)

    def test_entity_offsets(self):
        sample = self.generator.generate(
            "fr",
            "Marie Dupont",
            "Lausanne",
        )

        for entity in sample.entities:
            extracted = sample.text[entity.start : entity.end]

            if entity.label == "PERSON":
                self.assertEqual(extracted, "Marie Dupont")
            elif entity.label == "CITY":
                self.assertEqual(extracted, "Lausanne")

    def test_unsupported_language(self):
        with self.assertRaises(ValueError):
            self.generator.generate("en", "Marie Dupont", "Lausanne")

    def test_empty_person(self):
        with self.assertRaises(ValueError):
            self.generator.generate("fr", "", "Lausanne")
