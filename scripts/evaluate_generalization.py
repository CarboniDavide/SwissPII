from collections import defaultdict

import torch
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
)

from swisspii.benchmarks.generalization import GeneralizationBenchmark
from swisspii.datasets.transformer_encoder import TransformerDatasetEncoder
from swisspii.ml.metrics import NERMetrics


def main() -> None:
    model_path = "models/swisspii-baseline-v0.1"

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        fix_mistral_regex=True,
    )
    encoder = TransformerDatasetEncoder(tokenizer)

    model = AutoModelForTokenClassification.from_pretrained(model_path)
    model.eval()

    benchmark = GeneralizationBenchmark().build()
    metrics = NERMetrics(encoder.LABELS)

    grouped = defaultdict(lambda: {"predictions": [], "references": []})

    with torch.inference_mode():
        for sample in benchmark:
            encoded = encoder.encode(sample)

            input_ids = torch.tensor([encoded.input_ids])
            attention_mask = torch.tensor([encoded.attention_mask])

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )

            predicted = outputs.logits.argmax(dim=-1)[0].tolist()
            reference = list(encoded.labels)

            grouped[sample.language]["predictions"].append(predicted)
            grouped[sample.language]["references"].append(reference)

    for language, data in sorted(grouped.items()):
        result = metrics.evaluate(
            data["predictions"],
            data["references"],
        )

        print(
            f"{language}: "
            f"P={result['precision']:.4f}, "
            f"R={result['recall']:.4f}, "
            f"F1={result['f1']:.4f}"
        )


if __name__ == "__main__":
    main()
