import unittest

import torch

from swisspii.ml.collator import TokenBatchCollator


class TestTokenBatchCollator(unittest.TestCase):
    def setUp(self):
        self.collator = TokenBatchCollator(pad_token_id=1)

    def test_batch_shapes(self):
        batch = [
            {
                "input_ids": torch.tensor([0, 10, 2]),
                "attention_mask": torch.tensor([1, 1, 1]),
                "labels": torch.tensor([-100, 1, -100]),
            },
            {
                "input_ids": torch.tensor([0, 20, 21, 22, 2]),
                "attention_mask": torch.tensor([1, 1, 1, 1, 1]),
                "labels": torch.tensor([-100, 0, 0, 0, -100]),
            },
        ]

        result = self.collator(batch)

        self.assertEqual(result["input_ids"].shape, (2, 5))
        self.assertEqual(result["labels"].shape, (2, 5))

    def test_padding_values(self):
        batch = [
            {
                "input_ids": torch.tensor([0, 10]),
                "attention_mask": torch.tensor([1, 1]),
                "labels": torch.tensor([-100, 1]),
            },
            {
                "input_ids": torch.tensor([0, 20, 21]),
                "attention_mask": torch.tensor([1, 1, 1]),
                "labels": torch.tensor([-100, 0, 0]),
            },
        ]

        result = self.collator(batch)

        self.assertEqual(result["input_ids"][0, 2].item(), 1)
        self.assertEqual(result["attention_mask"][0, 2].item(), 0)
        self.assertEqual(result["labels"][0, 2].item(), -100)

    def test_no_padding_when_equal_length(self):
        batch = [
            {
                "input_ids": torch.tensor([0, 10, 2]),
                "attention_mask": torch.tensor([1, 1, 1]),
                "labels": torch.tensor([-100, 1, -100]),
            },
            {
                "input_ids": torch.tensor([0, 20, 2]),
                "attention_mask": torch.tensor([1, 1, 1]),
                "labels": torch.tensor([-100, 0, -100]),
            },
        ]

        result = self.collator(batch)

        self.assertEqual(result["input_ids"].shape, (2, 3))
        self.assertTrue(torch.all(result["attention_mask"] == 1))

    def test_empty_batch_rejected(self):
        with self.assertRaises(ValueError):
            self.collator([])
