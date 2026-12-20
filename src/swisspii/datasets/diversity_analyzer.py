from collections import Counter

from swisspii.datasets.generator import DatasetSample
from swisspii.datasets.validator import DatasetValidator


class DatasetDiversityAnalyzer:
    """Measure lexical and structural diversity of NER samples."""

    def __init__(self):
        self.validator = DatasetValidator()

    @staticmethod
    def _structure(sample: DatasetSample) -> str:
        """Replace annotated entities with their labels."""
        text = sample.text

        for entity in sorted(
            sample.entities,
            key=lambda item: item.start,
            reverse=True,
        ):
            text = text[: entity.start] + f"<{entity.label}>" + text[entity.end :]

        return text

    def analyze(
        self,
        samples: list[DatasetSample],
    ) -> dict:
        self.validator.validate_dataset(samples)

        structures = Counter(self._structure(sample) for sample in samples)

        languages = Counter(sample.language for sample in samples)

        total = len(samples)
        unique = len(structures)

        return {
            "samples": total,
            "unique_structures": unique,
            "structure_diversity_ratio": (round(unique / total, 4) if total else 0.0),
            "languages": dict(sorted(languages.items())),
            "most_common_structures": [
                {"structure": structure, "count": count}
                for structure, count in structures.most_common(10)
            ],
        }
