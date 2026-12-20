import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from swisspii.datasets.builder import SyntheticDatasetBuilder
from swisspii.datasets.transformer_encoder import (
    TransformerDatasetEncoder,
)
from swisspii.ml.collator import TokenBatchCollator
from swisspii.ml.torch_dataset import SwissPIITokenDataset


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(
        "FacebookAI/xlm-roberta-base",
        use_fast=True,
    )

    encoder = TransformerDatasetEncoder(tokenizer)

    datasets = SyntheticDatasetBuilder(seed=42).build_v4()

    train_dataset = SwissPIITokenDataset(
        datasets["train"],
        encoder,
    )

    collator = TokenBatchCollator(
        pad_token_id=tokenizer.pad_token_id,
    )

    loader = DataLoader(
        train_dataset,
        batch_size=8,
        shuffle=False,
        collate_fn=collator,
    )

    processed = 0
    valid_tokens = 0

    for batch_index, batch in enumerate(loader):
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        labels = batch["labels"]

        assert input_ids.shape == attention_mask.shape
        assert input_ids.shape == labels.shape

        assert input_ids.dtype == torch.long
        assert labels.dtype == torch.long

        assert torch.all(labels[attention_mask == 0] == -100)

        processed += input_ids.shape[0]
        valid_tokens += int((labels != -100).sum().item())

        if batch_index == 0:
            print(f"First batch shape: {tuple(input_ids.shape)}")

    assert processed == len(train_dataset)

    print(f"Processed samples: {processed}")
    print(f"Valid labeled tokens: {valid_tokens}")
    print(f"Total batches: {len(loader)}")


if __name__ == "__main__":
    main()
