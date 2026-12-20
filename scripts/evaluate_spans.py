from collections import defaultdict

import torch
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
)

from swisspii.benchmarks.generalization import GeneralizationBenchmark
from swisspii.ml.span_decoder import SpanDecoder
from swisspii.ml.span_metrics import EntitySpan, SpanMetrics


def main() -> None:
    model_path = "models/swisspii-baseline-v0.2"

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        use_fast=True,
        fix_mistral_regex=True,
    )

    model = AutoModelForTokenClassification.from_pretrained(model_path)
    model.eval()

    labels = tuple(
        model.config.id2label[index] for index in range(model.config.num_labels)
    )

    decoder = SpanDecoder(labels)
    benchmark = GeneralizationBenchmark().build_v3()

    grouped = defaultdict(
        lambda: {
            "predictions": [],
            "references": [],
            "invalid_bio": 0,
        }
    )

    with torch.inference_mode():
        for sample in benchmark:
            encoded = tokenizer(
                sample.text,
                return_offsets_mapping=True,
                return_special_tokens_mask=True,
                truncation=False,
            )

            input_ids = torch.tensor([encoded["input_ids"]])
            attention_mask = torch.tensor([encoded["attention_mask"]])

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )

            predicted_ids = outputs.logits.argmax(dim=-1)[0].tolist()

            references = [
                EntitySpan(
                    label=entity.label,
                    start=entity.start,
                    end=entity.end,
                )
                for entity in sample.entities
            ]

            try:
                predictions = decoder.decode(
                    label_ids=predicted_ids,
                    offsets=encoded["offset_mapping"],
                    special_mask=encoded["special_tokens_mask"],
                )
            except ValueError:
                grouped[sample.language]["invalid_bio"] += 1
                predictions = []

            grouped[sample.language]["predictions"].append(predictions)
            grouped[sample.language]["references"].append(references)

    for language, data in sorted(grouped.items()):
        result = SpanMetrics.evaluate(
            data["predictions"],
            data["references"],
        )

        print(
            f"{language}: "
            f"P={result['precision']:.4f}, "
            f"R={result['recall']:.4f}, "
            f"F1={result['f1']:.4f}, "
            f"invalid_BIO={data['invalid_bio']}"
        )


if __name__ == "__main__":
    main()
