import unittest

from swisspii.datasets.builder import SyntheticDatasetBuilder
from swisspii.datasets.diversity_analyzer import DatasetDiversityAnalyzer
from swisspii.datasets.generator import DatasetGenerator


class TestDatasetDiversityAnalyzer(unittest.TestCase):
    def setUp(self):
        self.analyzer = DatasetDiversityAnalyzer()
        self.generator = DatasetGenerator()

    def test_empty_dataset(self):
        report = self.analyzer.analyze([])
        self.assertEqual(report["samples"], 0)
        self.assertEqual(report["structure_diversity_ratio"], 0.0)

    def test_same_structure(self):
        first = self.generator.generate("fr", "Marie Dupont", "Lausanne")
        second = self.generator.generate("fr", "Anna Keller", "Geneve")

        # The original generator assigns the same ID.
        from dataclasses import replace

        second = replace(second, id="demo-fr-002")

        report = self.analyzer.analyze([first, second])

        self.assertEqual(report["unique_structures"], 1)
        self.assertEqual(report["structure_diversity_ratio"], 0.5)

    def test_different_languages(self):
        samples = [
            self.generator.generate("fr", "Marie Dupont", "Lausanne"),
            self.generator.generate("de", "Marie Dupont", "Lausanne"),
        ]

        report = self.analyzer.analyze(samples)

        self.assertEqual(report["unique_structures"], 2)

    def test_v3_dataset(self):
        datasets = SyntheticDatasetBuilder(seed=42).build_v3()

        report = self.analyzer.analyze(datasets["train"])

        self.assertEqual(report["samples"], 360)
        self.assertEqual(report["unique_structures"], 6)
