import argparse
import json
import random
import shutil
from pathlib import Path

import torch
import transformers
from huggingface_hub import HfApi
from torch.utils.data import DataLoader
from transformers import AutoModelForTokenClassification, AutoTokenizer

from swisspii.datasets.builder import SyntheticDatasetBuilder
from swisspii.datasets.transformer_encoder import TransformerDatasetEncoder
from swisspii.ml.collator import TokenBatchCollator
from swisspii.ml.torch_dataset import SwissPIITokenDataset
from swisspii.ml.trainer import SwissPIITrainer


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train SwissPII v0.3 from the base model."
    )
    parser.add_argument("--output-dir", default="models/swisspii-baseline-v0.3")
    parser.add_argument(
        "--revision", default="main", help="Base model revision to resolve."
    )
    args = parser.parse_args()
    output = Path(args.output_dir)
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"Output directory is not empty: {output}")

    seed = 42
    random.seed(seed)
    torch.manual_seed(seed)
    model_name = "FacebookAI/xlm-roberta-base"
    revision = HfApi().model_info(model_name, revision=args.revision).sha
    if not revision:
        raise RuntimeError("Could not resolve the base model revision")
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, revision=revision, use_fast=True, fix_mistral_regex=False
    )
    encoder = TransformerDatasetEncoder(tokenizer)
    datasets = SyntheticDatasetBuilder(seed=seed).build_v6()
    collator = TokenBatchCollator(tokenizer.pad_token_id)
    train = SwissPIITokenDataset(datasets["train"], encoder)
    validation = SwissPIITokenDataset(datasets["validation"], encoder)
    train_loader = DataLoader(train, batch_size=4, shuffle=True, collate_fn=collator)
    validation_loader = DataLoader(
        validation, batch_size=4, shuffle=False, collate_fn=collator
    )
    id2label = dict(enumerate(encoder.LABELS))
    model = AutoModelForTokenClassification.from_pretrained(
        model_name,
        revision=revision,
        num_labels=len(encoder.LABELS),
        id2label=id2label,
        label2id={label: index for index, label in id2label.items()},
    )
    trainer = SwissPIITrainer(model, torch.optim.AdamW(model.parameters(), lr=2e-5))
    print("Starting v0.3 training", flush=True)
    train_loss = trainer.train_epoch(train_loader)
    validation_loss = trainer.evaluate_loss(validation_loader)
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output, safe_serialization=True)
    tokenizer.save_pretrained(output)
    metadata = {
        "base_model": model_name,
        "base_revision": revision,
        "dataset": "SyntheticDatasetBuilder.build_v6",
        "split_sizes": {name: len(samples) for name, samples in datasets.items()},
        "seed": seed,
        "epochs": 1,
        "batch_size": 4,
        "learning_rate": 2e-5,
        "train_loss": train_loss,
        "validation_loss": validation_loss,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "fix_mistral_regex": False,
    }
    (output / "training_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    shutil.copyfile("docs/model_card_v0.3.md", output / "README.md")
    shutil.copyfile("LICENSE", output / "LICENSE")
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
