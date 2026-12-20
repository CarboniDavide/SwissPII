import argparse
from collections import defaultdict

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from swisspii.benchmarks.generalization import GeneralizationBenchmark
from swisspii.core.labels import EntityLabel
from swisspii.ml.span_decoder import SpanDecoder
from swisspii.ml.span_metrics import EntitySpan, SpanMetrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-dir",
        default="models/swisspii-baseline-v0.2",
    )
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_dir,
        use_fast=True,
        fix_mistral_regex=True,
    )
    model = AutoModelForTokenClassification.from_pretrained(args.model_dir)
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
            outputs = model(
                input_ids=torch.tensor([encoded["input_ids"]]),
                attention_mask=torch.tensor([encoded["attention_mask"]]),
            )
            predicted_ids = outputs.logits.argmax(dim=-1)[0].tolist()
            references = [
                EntitySpan(entity.label, entity.start, entity.end)
                for entity in sample.entities
            ]

            try:
                predictions = decoder.decode(
                    predicted_ids,
                    encoded["offset_mapping"],
                    encoded["special_tokens_mask"],
                )
            except ValueError:
                grouped[sample.language]["invalid_bio"] += 1
                predictions = []

            grouped[sample.language]["predictions"].append(predictions)
            grouped[sample.language]["references"].append(references)

    categories = tuple(EntityLabel)
    for language, data in sorted(grouped.items()):
        overall = SpanMetrics.evaluate(
            data["predictions"],
            data["references"],
        )
        print(
            f"{language}: P={overall['precision']:.4f} "
            f"R={overall['recall']:.4f} F1={overall['f1']:.4f} "
            f"invalid_BIO={data['invalid_bio']}"
        )
        for category in categories:
            category_result = SpanMetrics.evaluate_by_category(
                data["predictions"],
                data["references"],
                category.value,
            )
            if category_result["tp"] or category_result["fp"] or category_result["fn"]:
                print(
                    f"  {category.value}: P={category_result['precision']:.4f} "
                    f"R={category_result['recall']:.4f} "
                    f"F1={category_result['f1']:.4f}"
                )


if __name__ == "__main__":
    main()
