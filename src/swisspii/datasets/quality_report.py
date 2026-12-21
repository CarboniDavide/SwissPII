import json
from collections import Counter
from pathlib import Path

from swisspii.datasets.generator import DatasetSample
from swisspii.datasets.multilingual_templates import MultilingualTemplateRegistry
from swisspii.datasets.validator import DatasetValidator


class DatasetQualityReporter:
    """Audit synthetic dataset splits and export quality metrics."""

    def __init__(self):
        self.validator = DatasetValidator()
        self.template_ids = tuple(
            template.id for template in MultilingualTemplateRegistry().list_templates()
        )

    def generate(
        self,
        datasets: dict[str, list[DatasetSample]],
    ) -> dict:
        expected = {"train", "validation", "test"}

        if set(datasets) != expected:
            raise ValueError("Expected train, validation and test splits")

        all_ids = set()
        identities = {}
        texts = {}
        report = {"splits": {}, "leakage": {}}

        for split, samples in datasets.items():
            self.validator.validate_dataset(samples)

            languages = Counter()
            labels = Counter()
            templates = Counter()
            identities[split] = set()
            texts[split] = set()

            for sample in samples:
                if sample.id in all_ids:
                    raise ValueError("Duplicate ID across splits")
                all_ids.add(sample.id)

                languages[sample.language] += 1
                texts[split].add(sample.text)

                matched = [
                    template_id
                    for template_id in self.template_ids
                    if sample.id.endswith(template_id)
                ]

                templates[matched[0] if matched else "unknown"] += 1

                for entity in sample.entities:
                    labels[str(entity.label)] += 1

                    if entity.label == "PERSON":
                        identities[split].add(sample.text[entity.start : entity.end])

            report["splits"][split] = {
                "samples": len(samples),
                "languages": dict(sorted(languages.items())),
                "labels": dict(sorted(labels.items())),
                "templates": dict(sorted(templates.items())),
                "unique_texts": len(texts[split]),
                "duplicate_texts": len(samples) - len(texts[split]),
                "unique_persons": len(identities[split]),
            }

        pairs = (
            ("train", "validation"),
            ("train", "test"),
            ("validation", "test"),
        )

        for left, right in pairs:
            key = f"{left}_vs_{right}"

            report["leakage"][key] = {
                "shared_persons": len(identities[left] & identities[right]),
                "shared_texts": len(texts[left] & texts[right]),
            }

        return report

    @staticmethod
    def export(report: dict, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                report,
                indent=2,
                ensure_ascii=False,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
