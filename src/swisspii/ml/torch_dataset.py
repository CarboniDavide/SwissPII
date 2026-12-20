import torch
from torch.utils.data import Dataset

from swisspii.datasets.generator import DatasetSample
from swisspii.datasets.transformer_encoder import (
    TransformerDatasetEncoder,
)


class SwissPIITokenDataset(Dataset):
    """PyTorch dataset for SwissPII token classification."""

    def __init__(
        self,
        samples: list[DatasetSample],
        encoder: TransformerDatasetEncoder,
    ):
        self.encoded = [encoder.encode(sample) for sample in samples]

    def __len__(self) -> int:
        return len(self.encoded)

    def __getitem__(self, index: int) -> dict:
        sample = self.encoded[index]

        return {
            "input_ids": torch.tensor(sample.input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(sample.attention_mask, dtype=torch.long),
            "labels": torch.tensor(sample.labels, dtype=torch.long),
        }
