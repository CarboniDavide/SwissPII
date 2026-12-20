import unittest

from swisspii.datasets.template_registry import TemplateRegistry


class TestTemplateRegistry(unittest.TestCase):
    def setUp(self):
        self.registry = TemplateRegistry()

    def test_languages(self):
        for language in ("fr", "de", "it"):
            self.assertEqual(
                len(self.registry.list_templates(language)),
                2,
            )

    def test_render(self):
        text, entities = self.registry.render(
            "fr-admin-001",
            {"PERSON": "Marie Dupont", "CITY": "Lausanne"},
        )

        self.assertEqual(len(entities), 2)
        self.assertIn("Marie Dupont", text)

    def test_offsets(self):
        text, entities = self.registry.render(
            "it-admin-001",
            {"PERSON": "Luca Bianchi", "CITY": "Lugano"},
        )

        self.assertEqual(
            text[entities[0].start : entities[0].end],
            "Luca Bianchi",
        )
        self.assertEqual(
            text[entities[1].start : entities[1].end],
            "Lugano",
        )

    def test_missing_value(self):
        with self.assertRaises(ValueError):
            self.registry.render(
                "fr-admin-001",
                {"PERSON": "Marie Dupont"},
            )

    def test_unknown_template(self):
        with self.assertRaises(KeyError):
            self.registry.get("unknown")

    def test_deterministic_rendering(self):
        values = {"PERSON": "Anna Keller", "CITY": "Bern"}

        first = self.registry.render("de-work-001", values)
        second = self.registry.render("de-work-001", values)

        self.assertEqual(first, second)
