import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from swisspii.benchmarks.generalization import GeneralizationBenchmark
from swisspii.ml.span_decoder import SpanDecoder
from swisspii.ml.span_metrics import EntitySpan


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

    for sample in GeneralizationBenchmark().build_v3():
        encoded = tokenizer(
            sample.text,
            return_offsets_mapping=True,
            return_special_tokens_mask=True,
            truncation=False,
        )

        with torch.inference_mode():
            outputs = model(
                input_ids=torch.tensor([encoded["input_ids"]]),
                attention_mask=torch.tensor([encoded["attention_mask"]]),
            )

        predicted_ids = outputs.logits.argmax(dim=-1)[0].tolist()

        expected = [EntitySpan(e.label, e.start, e.end) for e in sample.entities]

        error = None
        try:
            predicted = decoder.decode(
                predicted_ids,
                encoded["offset_mapping"],
                encoded["special_tokens_mask"],
            )
        except ValueError as exc:
            predicted = []
            error = str(exc)

        if predicted != expected or error:
            print(f"\nID: {sample.id}")
            print(f"Text: {sample.text}")
            print(f"Expected: {expected}")
            print(f"Predicted: {predicted}")
            print(f"BIO error: {error}")

            if error:
                tokens = tokenizer.convert_ids_to_tokens(encoded["input_ids"])

                for token, label_id in zip(tokens, predicted_ids, strict=True):
                    print(f"  {token:18} {labels[label_id]}")


if __name__ == "__main__":
    main()
