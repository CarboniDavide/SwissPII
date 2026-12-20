from transformers import AutoTokenizer

from swisspii.datasets.generator import DatasetEntity, DatasetSample
from swisspii.datasets.transformer_encoder import (
    TransformerDatasetEncoder,
)


def main():
    tokenizer = AutoTokenizer.from_pretrained(
        "FacebookAI/xlm-roberta-base",
        use_fast=True,
    )

    encoder = TransformerDatasetEncoder(tokenizer)

    sample = DatasetSample(
        id="transformer-001",
        language="fr",
        text="Marie Dupont habite à Lausanne.",
        entities=(
            DatasetEntity("PERSON", 0, 12),
            DatasetEntity("CITY", 22, 30),
        ),
    )

    result = encoder.encode(sample)

    tokens = tokenizer.convert_ids_to_tokens(result.input_ids)

    for token, label_id in zip(tokens, result.labels, strict=True):
        label = "IGNORED" if label_id == -100 else encoder.LABELS[label_id]
        print(f"{token:20} {label}")


if __name__ == "__main__":
    main()
