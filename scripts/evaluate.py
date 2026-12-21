import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from swisspii.benchmarks.generalization import GeneralizationBenchmark
from swisspii.benchmarks.independence import BenchmarkIndependenceChecker
from swisspii.datasets.builder import SyntheticDatasetBuilder
from swisspii.ml.span_decoder import SpanDecoder
from swisspii.ml.span_metrics import EntitySpan, SpanMetrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a SwissPII checkpoint.")
    parser.add_argument("--model-dir", default="models/swisspii-baseline-v0.3")
    args = parser.parse_args()
    model_path = Path(args.model_dir)
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, use_fast=True, fix_mistral_regex=False
    )
    model = AutoModelForTokenClassification.from_pretrained(model_path)
    model.eval()
    labels = tuple(model.config.id2label[i] for i in range(model.config.num_labels))
    decoder = SpanDecoder(labels, strict=False)
    benchmark = GeneralizationBenchmark().build()
    splits = SyntheticDatasetBuilder(seed=42).build()
    checker = BenchmarkIndependenceChecker()
    independence = {
        name: checker.check(samples, benchmark) for name, samples in splits.items()
    }
    if any(result["exact_overlaps"] for result in independence.values()):
        raise ValueError(f"Benchmark overlaps dataset: {independence}")

    output = {
        "benchmark": "generalization_v4",
        "independence": independence,
        "groups": {},
    }
    for name, samples in (("synthetic_test", splits["test"]), ("challenge", benchmark)):
        grouped = defaultdict(
            lambda: {"predictions": [], "references": [], "invalid_bio": 0}
        )
        with torch.inference_mode():
            for sample in samples:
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
                predictions = decoder.decode(
                    outputs.logits.argmax(dim=-1)[0].tolist(),
                    encoded["offset_mapping"],
                    encoded["special_tokens_mask"],
                )
                group = grouped[sample.language]
                if decoder.invalid_transitions:
                    group["invalid_bio"] += 1
                    continue
                group["predictions"].append(predictions)
                group["references"].append(
                    [EntitySpan(e.label, e.start, e.end) for e in sample.entities]
                )
        report = {}
        for language, data in sorted(grouped.items()):
            categories = sorted(
                {
                    span.label
                    for sequences in (data["predictions"], data["references"])
                    for spans in sequences
                    for span in spans
                }
            )
            report[language] = {
                "evaluated_samples": len(data["references"]),
                "excluded_invalid_bio_samples": data["invalid_bio"],
                "overall": SpanMetrics.evaluate(
                    data["predictions"], data["references"]
                ),
                "categories": {
                    category: SpanMetrics.evaluate_by_category(
                        data["predictions"], data["references"], category
                    )
                    for category in categories
                },
            }
        output["groups"][name] = report
    result = json.dumps(output, indent=2)
    (model_path / "evaluation.json").write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
