import re
from dataclasses import dataclass

from swisspii.datasets.generator import DatasetSample
from swisspii.datasets.validator import DatasetValidator


@dataclass(frozen=True)
class BIOEncodedSample:
    id: str
    tokens: tuple[str, ...]
    tags: tuple[str, ...]


class BIOEncoder:
    """Convert character-span annotations to BIO word labels."""

    TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", re.UNICODE)

    def __init__(self):
        self.validator = DatasetValidator()

    def encode(self, sample: DatasetSample) -> BIOEncodedSample:
        self.validator.validate_sample(sample)

        matches = list(self.TOKEN_PATTERN.finditer(sample.text))
        tokens = tuple(match.group() for match in matches)
        tags = ["O"] * len(tokens)

        for entity in sample.entities:
            covered = [
                index
                for index, match in enumerate(matches)
                if match.start() < entity.end and match.end() > entity.start
            ]

            if not covered:
                raise ValueError("Entity has no matching token")

            first = matches[covered[0]]
            last = matches[covered[-1]]

            if first.start() != entity.start or last.end() != entity.end:
                raise ValueError("Entity boundaries do not align with tokens")

            for position, token_index in enumerate(covered):
                if tags[token_index] != "O":
                    raise ValueError("Overlapping token labels")

                prefix = "B" if position == 0 else "I"
                tags[token_index] = f"{prefix}-{entity.label}"

        return BIOEncodedSample(
            id=sample.id,
            tokens=tokens,
            tags=tuple(tags),
        )
