import unittest

import torch

from swisspii.datasets.generator import DatasetEntity, DatasetSample
from swisspii.datasets.transformer_encoder import TransformerEncodedSample
from swisspii.ml.torch_dataset import SwissPIITokenDataset


class FakeEncoder:
    def encode(self, sample):
        return TransformerEncodedSample(
            id=sample.id,
            input_ids=(0, 42, 2),
            attention_mask=(1, 1, 1),
            labels=(-100, 1, -100),
        )


class TestSwissPIITokenDataset(unittest.TestCase):
    def setUp(self):
        self.samples = [
            DatasetSample(
                id="torch-001",
                language="fr",
                text="Marie",
                entities=(DatasetEntity("PERSON", 0, 5),),
            )
        ]

    def test_length(self):
        dataset = SwissPIITokenDataset(self.samples, FakeEncoder())
        self.assertEqual(len(dataset), 1)

    def test_tensor_types(self):
        dataset = SwissPIITokenDataset(self.samples, FakeEncoder())

        item = dataset[0]

        for value in item.values():
            self.assertEqual(value.dtype, torch.long)

    def test_tensor_shapes(self):
        dataset = SwissPIITokenDataset(self.samples, FakeEncoder())

        item = dataset[0]

        self.assertEqual(item["input_ids"].shape, (3,))
        self.assertEqual(item["labels"].shape, (3,))
