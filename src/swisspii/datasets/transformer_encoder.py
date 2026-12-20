from dataclasses import dataclass

from swisspii.datasets.generator import DatasetSample
from swisspii.datasets.validator import DatasetValidator


@dataclass(frozen=True)
class TransformerEncodedSample:
    id: str
    input_ids: tuple[int, ...]
    attention_mask: tuple[int, ...]
    labels: tuple[int, ...]


class TransformerDatasetEncoder:
    """Align character-span NER labels with Transformer tokens."""

    LABELS = (
        "O",
        "B-PERSON",
        "I-PERSON",
        "B-CITY",
        "I-CITY",
        "B-EMAIL",
        "I-EMAIL",
        "B-AHV_AVS",
        "I-AHV_AVS",
        "B-ADDRESS",
        "I-ADDRESS",
        "B-STREET",
        "I-STREET",
        "B-POSTAL_CODE",
        "I-POSTAL_CODE",
        "B-CANTON",
        "I-CANTON",
        "B-PHONE",
        "I-PHONE",
        "B-UID",
        "I-UID",
        "B-IBAN",
        "I-IBAN",
        "B-ORGANIZATION",
        "I-ORGANIZATION",
        "B-DATE",
        "I-DATE",
    )

    def __init__(self, tokenizer):
        if not tokenizer.is_fast:
            raise ValueError("A fast tokenizer is required")

        self.tokenizer = tokenizer
        self.validator = DatasetValidator()
        self.label_to_id = {label: index for index, label in enumerate(self.LABELS)}

    def encode(self, sample: DatasetSample) -> TransformerEncodedSample:
        self.validator.validate_sample(sample)

        encoded = self.tokenizer(
            sample.text,
            return_offsets_mapping=True,
            return_special_tokens_mask=True,
            truncation=False,
        )

        offsets = encoded["offset_mapping"]
        special_mask = encoded["special_tokens_mask"]

        labels = []
        started = set()
        coverage = {index: [] for index in range(len(sample.entities))}

        for (start, end), is_special in zip(offsets, special_mask, strict=True):
            if is_special or start == end:
                labels.append(-100)
                continue

            if start < 0 or end > len(sample.text) or start >= end:
                raise ValueError("Invalid tokenizer offsets")

            matches = [
                index
                for index, entity in enumerate(sample.entities)
                if start < entity.end and end > entity.start
            ]

            if len(matches) > 1:
                raise ValueError("Token overlaps multiple entities")

            if not matches:
                labels.append(self.label_to_id["O"])
                continue

            entity_index = matches[0]
            entity = sample.entities[entity_index]

            if start < entity.start or end > entity.end:
                raise ValueError("Token crosses entity boundary")

            coverage[entity_index].append((start, end))

            prefix = "I" if entity_index in started else "B"
            started.add(entity_index)

            label = f"{prefix}-{entity.label}"

            if label not in self.label_to_id:
                raise ValueError(f"Unsupported entity label: {label}")

            labels.append(self.label_to_id[label])

        for index, entity in enumerate(sample.entities):
            spans = sorted(coverage[index])

            if not spans:
                raise ValueError("Entity has no matching tokens")

            # Some tokenizers omit whitespace between subwords.
            # We require every non-whitespace character to be covered.
            for position in range(entity.start, entity.end):
                if sample.text[position].isspace():
                    continue

                if not any(start <= position < end for start, end in spans):
                    raise ValueError("Entity contains uncovered characters")

        if not (
            len(encoded["input_ids"]) == len(encoded["attention_mask"]) == len(labels)
        ):
            raise ValueError("Inconsistent encoded sequence lengths")

        return TransformerEncodedSample(
            id=sample.id,
            input_ids=tuple(encoded["input_ids"]),
            attention_mask=tuple(encoded["attention_mask"]),
            labels=tuple(labels),
        )
