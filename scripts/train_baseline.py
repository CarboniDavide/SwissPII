import random

import torch
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
)

from swisspii.datasets.builder import SyntheticDatasetBuilder
from swisspii.datasets.transformer_encoder import (
    TransformerDatasetEncoder,
)
from swisspii.ml.collator import TokenBatchCollator
from swisspii.ml.torch_dataset import SwissPIITokenDataset
from swisspii.ml.trainer import SwissPIITrainer


def main() -> None:
    seed = 42

    random.seed(seed)
    torch.manual_seed(seed)

    model_name = "FacebookAI/xlm-roberta-base"

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        use_fast=True,
    )

    encoder = TransformerDatasetEncoder(tokenizer)
    datasets = SyntheticDatasetBuilder(seed=seed).build_v4()

    collator = TokenBatchCollator(tokenizer.pad_token_id)

    train_dataset = SwissPIITokenDataset(
        datasets["train"],
        encoder,
    )
    validation_dataset = SwissPIITokenDataset(
        datasets["validation"],
        encoder,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=4,
        shuffle=True,
        collate_fn=collator,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=4,
        shuffle=False,
        collate_fn=collator,
    )

    id2label = dict(enumerate(encoder.LABELS))
    label2id = {label: index for index, label in id2label.items()}

    model = AutoModelForTokenClassification.from_pretrained(
        model_name,
        num_labels=len(encoder.LABELS),
        id2label=id2label,
        label2id=label2id,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=2e-5,
    )

    trainer = SwissPIITrainer(
        model=model,
        optimizer=optimizer,
        device="cpu",
    )

    print("Starting training...", flush=True)

    train_loss = trainer.train_epoch(train_loader)
    validation_loss = trainer.evaluate_loss(validation_loader)

    print(f"Train loss: {train_loss:.4f}", flush=True)
    print(f"Validation loss: {validation_loss:.4f}", flush=True)

    output_dir = "models/swisspii-baseline-v0.1"

    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    print(f"Model saved to: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
