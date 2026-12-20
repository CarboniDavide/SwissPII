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
from swisspii.ml.metrics import NERMetrics
from swisspii.ml.torch_dataset import SwissPIITokenDataset


def main() -> None:
    model_path = "models/swisspii-baseline-v0.2"

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        fix_mistral_regex=True,
    )

    encoder = TransformerDatasetEncoder(tokenizer)

    samples = SyntheticDatasetBuilder(seed=42).build_v5()["test"]

    dataset = SwissPIITokenDataset(samples, encoder)

    loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=False,
        collate_fn=TokenBatchCollator(tokenizer.pad_token_id),
    )

    model = AutoModelForTokenClassification.from_pretrained(model_path)
    model.eval()

    predictions = []
    references = []

    with torch.inference_mode():
        for batch in loader:
            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
            )

            predicted = outputs.logits.argmax(dim=-1)

            predictions.extend(predicted.tolist())
            references.extend(batch["labels"].tolist())

    metrics = NERMetrics(encoder.LABELS).evaluate(
        predictions,
        references,
    )

    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")
    print(f"F1: {metrics['f1']:.4f}")

    print("\nPer-category results:")

    for label, values in metrics["report"].items():
        if label in ("micro avg", "macro avg", "weighted avg"):
            continue

        if isinstance(values, dict):
            print(
                f"{label}: "
                f"P={values['precision']:.4f}, "
                f"R={values['recall']:.4f}, "
                f"F1={values['f1-score']:.4f}"
            )


if __name__ == "__main__":
    main()
