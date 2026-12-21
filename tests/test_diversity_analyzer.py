import unittest

from swisspii.datasets.builder import SyntheticDatasetBuilder
from swisspii.datasets.diversity_analyzer import DatasetDiversityAnalyzer
from swisspii.datasets.generator import DatasetSample
from swisspii.datasets.template_registry import TemplateRegistry


class TestDatasetDiversityAnalyzer(unittest.TestCase):
    def setUp(self):
        self.analyzer = DatasetDiversityAnalyzer()
        self.registry = TemplateRegistry()

    def sample(self, template_id, person, city):
        template = self.registry.get(template_id)
        text, entities = self.registry.render(
            template_id, {"PERSON": person, "CITY": city}
        )
        return DatasetSample(
            f"{template_id}-{person}", template.language, text, entities
        )

    def test_empty_dataset(self):
        report = self.analyzer.analyze([])
        self.assertEqual(report["samples"], 0)
        self.assertEqual(report["structure_diversity_ratio"], 0.0)

    def test_same_structure(self):
        first = self.sample("fr-admin-001", "Marie Dupont", "Lausanne")
        second = self.sample("fr-admin-001", "Anna Keller", "Geneve")

        report = self.analyzer.analyze([first, second])

        self.assertEqual(report["unique_structures"], 1)
        self.assertEqual(report["structure_diversity_ratio"], 0.5)

    def test_different_languages(self):
        samples = [
            self.sample("fr-admin-001", "Marie Dupont", "Lausanne"),
            self.sample("de-admin-001", "Marie Dupont", "Lausanne"),
        ]

        report = self.analyzer.analyze(samples)

        self.assertEqual(report["unique_structures"], 2)

    def test_multilingual_dataset(self):
        datasets = SyntheticDatasetBuilder(seed=42).build()

        report = self.analyzer.analyze(datasets["train"])

        self.assertEqual(report["samples"], len(datasets["train"]))
        self.assertGreater(report["unique_structures"], 6)
