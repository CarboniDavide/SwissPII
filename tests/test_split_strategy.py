import unittest

from swisspii.datasets.split_strategy import DatasetSplitStrategy


class TestDatasetSplitStrategy(unittest.TestCase):
    def setUp(self):
        self.strategy = DatasetSplitStrategy(seed=42)
        self.identities = [f"Person {i}" for i in range(10)]

    def test_split_sizes(self):
        result = self.strategy.split(self.identities)

        self.assertEqual(len(result.train), 6)
        self.assertEqual(len(result.validation), 2)
        self.assertEqual(len(result.test), 2)

    def test_no_identity_leakage(self):
        result = self.strategy.split(self.identities)

        train = set(result.train)
        validation = set(result.validation)
        test = set(result.test)

        self.assertFalse(train & validation)
        self.assertFalse(train & test)
        self.assertFalse(validation & test)

    def test_all_identities_preserved(self):
        result = self.strategy.split(self.identities)

        combined = result.train + result.validation + result.test

        self.assertEqual(set(combined), set(self.identities))

    def test_reproducibility(self):
        first = self.strategy.split(self.identities)
        second = DatasetSplitStrategy(42).split(list(reversed(self.identities)))

        self.assertEqual(first, second)

    def test_duplicate_identities(self):
        with self.assertRaises(ValueError):
            self.strategy.split(["Anna", "Anna", "Luca"])

    def test_insufficient_identities(self):
        with self.assertRaises(ValueError):
            self.strategy.split(["Anna", "Luca"])
