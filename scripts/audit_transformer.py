from collections import Counter

from transformers import AutoTokenizer

from swisspii.datasets.builder import SyntheticDatasetBuilder
from swisspii.datasets.transformer_encoder import (
    TransformerDatasetEncoder,
)


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(
        "FacebookAI/xlm-roberta-base",
        use_fast=True,
    )

    encoder = TransformerDatasetEncoder(tokenizer)
    datasets = SyntheticDatasetBuilder(seed=42).build_v4()

    total_success = 0
    total_failed = 0
    reasons = Counter()

    for split, samples in datasets.items():
        successful = 0
        failed = 0

        for sample in samples:
            try:
                encoder.encode(sample)
                successful += 1
            except ValueError as error:
                failed += 1
                reasons[str(error)] += 1

        total_success += successful
        total_failed += failed

        print(f"{split}: {successful} successful, {failed} failed")

    print(f"Total: {total_success} successful, {total_failed} failed")

    if reasons:
        print("\nFailure reasons:")
        for reason, count in reasons.most_common():
            print(f"{count}: {reason}")


if __name__ == "__main__":
    main()
