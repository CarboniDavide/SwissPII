import unittest

from swisspii.datasets.extended_templates import ExtendedTemplateRegistry


class TestExtendedTemplateRegistry(unittest.TestCase):
    def setUp(self):
        self.registry = ExtendedTemplateRegistry()

    def test_template_count(self):
        self.assertEqual(len(self.registry.list_templates()), 15)

    def test_language_balance(self):
        for language in ("fr", "de", "it"):
            self.assertEqual(
                len(self.registry.list_templates(language)),
                5,
            )

    def test_email_annotations(self):
        text, entities = self.registry.render(
            "fr-email-002",
            {
                "PERSON": "Marie Dupont",
                "EMAIL": "synthetic@example.com",
            },
        )

        self.assertEqual(
            [entity.label for entity in entities],
            ["PERSON", "EMAIL"],
        )

        for entity in entities:
            self.assertTrue(text[entity.start : entity.end])

    def test_negative_example(self):
        text, entities = self.registry.render(
            "it-negative-001",
            {},
        )

        self.assertTrue(text)
        self.assertEqual(entities, ())

    def test_repeated_rendering(self):
        values = {
            "PERSON": "Anna Keller",
            "AHV_AVS": "756.0000.0000.02",
        }

        first = self.registry.render("de-admin-002", values)
        second = self.registry.render("de-admin-002", values)

        self.assertEqual(first, second)
