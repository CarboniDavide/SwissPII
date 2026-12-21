from collections.abc import Iterable

from swisspii.core.labels import EntityLabel
from swisspii.datasets.generator import DatasetSample


class DatasetValidator:
    """Validate synthetic NER dataset annotations."""

    SUPPORTED_LANGUAGES = frozenset({"it", "fr", "de", "en"})
    ALLOWED_LABELS = frozenset(EntityLabel)

    def validate_sample(self, sample: DatasetSample) -> None:
        if not isinstance(sample, DatasetSample):
            raise TypeError("Expected a DatasetSample")

        if not sample.id.strip():
            raise ValueError("Sample ID cannot be empty")

        if sample.language not in self.SUPPORTED_LANGUAGES:
            raise ValueError("Unsupported language")

        if not sample.text.strip():
            raise ValueError("Sample text cannot be empty")

        spans = []

        for entity in sample.entities:
            if entity.label not in self.ALLOWED_LABELS:
                raise ValueError(f"Unknown label: {entity.label}")

            if not (0 <= entity.start < entity.end <= len(sample.text)):
                raise ValueError("Invalid entity offsets")

            spans.append((entity.start, entity.end))

        spans.sort()

        for previous, current in zip(spans, spans[1:], strict=False):
            if previous[1] > current[0]:
                raise ValueError("Overlapping entities")

    def validate_dataset(
        self,
        samples: Iterable[DatasetSample],
    ) -> None:
        seen_ids = set()

        for sample in samples:
            self.validate_sample(sample)

            if sample.id in seen_ids:
                raise ValueError(f"Duplicate sample ID: {sample.id}")

            seen_ids.add(sample.id)
