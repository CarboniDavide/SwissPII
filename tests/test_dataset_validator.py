import unittest
from dataclasses import replace

from swisspii.datasets.generator import (
    DatasetEntity,
    DatasetSample,
)
from swisspii.datasets.validator import DatasetValidator


class TestDatasetValidator(unittest.TestCase):
    def setUp(self):
        self.validator = DatasetValidator()
        self.sample = DatasetSample(
            id="demo-fr-001",
            language="fr",
            text="Marie Dupont à Lausanne",
            entities=(
                DatasetEntity("PERSON", 0, 12),
                DatasetEntity("CITY", 15, 23),
            ),
        )

    def test_valid_sample(self):
        self.validator.validate_sample(self.sample)

    def test_valid_dataset(self):
        samples = [
            self.sample,
            replace(self.sample, id="demo-fr-002"),
        ]
        self.validator.validate_dataset(samples)

    def test_duplicate_ids(self):
        with self.assertRaises(ValueError):
            self.validator.validate_dataset(
                [
                    self.sample,
                    self.sample,
                ]
            )

    def test_invalid_language(self):
        sample = replace(self.sample, language="xx")
        with self.assertRaises(ValueError):
            self.validator.validate_sample(sample)

    def test_invalid_offsets(self):
        sample = replace(
            self.sample,
            entities=(DatasetEntity("PERSON", 0, 999),),
        )
        with self.assertRaises(ValueError):
            self.validator.validate_sample(sample)

    def test_unknown_label(self):
        sample = replace(
            self.sample,
            entities=(DatasetEntity("UNKNOWN", 0, 5),),
        )
        with self.assertRaises(ValueError):
            self.validator.validate_sample(sample)

    def test_overlapping_entities(self):
        sample = replace(
            self.sample,
            entities=(
                DatasetEntity("PERSON", 0, 10),
                DatasetEntity("CITY", 5, 15),
            ),
        )
        with self.assertRaises(ValueError):
            self.validator.validate_sample(sample)

    def test_empty_id(self):
        sample = replace(self.sample, id="")
        with self.assertRaises(ValueError):
            self.validator.validate_sample(sample)
