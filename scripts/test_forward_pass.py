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


def main() -> None:
    torch.manual_seed(42)

    model_name = "FacebookAI/xlm-roberta-base"

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        use_fast=True,
    )

    encoder = TransformerDatasetEncoder(tokenizer)

    samples = SyntheticDatasetBuilder(seed=42).build_v4()["train"]

    dataset = SwissPIITokenDataset(samples, encoder)

    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=False,
        collate_fn=TokenBatchCollator(tokenizer.pad_token_id),
    )

    id2label = {index: label for index, label in enumerate(encoder.LABELS)}
    label2id = {label: index for index, label in id2label.items()}

    model = AutoModelForTokenClassification.from_pretrained(
        model_name,
        num_labels=len(encoder.LABELS),
        id2label=id2label,
        label2id=label2id,
    )

    model.eval()
    batch = next(iter(loader))

    with torch.inference_mode():
        outputs = model(**batch)

    print("Batch shape:", tuple(batch["input_ids"].shape))
    print("Logits shape:", tuple(outputs.logits.shape))
    print("Loss:", outputs.loss.item())

    assert outputs.logits.shape[:2] == batch["input_ids"].shape
    assert outputs.logits.shape[-1] == len(encoder.LABELS)
    assert torch.isfinite(outputs.loss)

    print("Forward pass successful")


if __name__ == "__main__":
    main()
