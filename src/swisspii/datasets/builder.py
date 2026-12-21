import random
from dataclasses import replace
from pathlib import Path

from swisspii.datasets.comprehensive_templates import ComprehensiveTemplateRegistry
from swisspii.datasets.extended_templates import ExtendedTemplateRegistry
from swisspii.datasets.generator import DatasetGenerator, DatasetSample
from swisspii.datasets.multilingual_templates import MultilingualTemplateRegistry
from swisspii.datasets.split_strategy import DatasetSplitStrategy
from swisspii.datasets.template_registry import TemplateRegistry
from swisspii.datasets.validator import DatasetValidator
from swisspii.datasets.value_provider import SyntheticValueProvider


class SyntheticDatasetBuilder:
    """Build reproducible multilingual synthetic NER datasets."""

    LANGUAGES = ("fr", "de", "it")

    # Fictional identities for development only.
    PERSONS = (
        "Marie Dupont",
        "Luca Bianchi",
        "Anna Keller",
        "Sophie Martin",
        "Marco Rossi",
        "Laura Meier",
        "Thomas Weber",
        "Elena Moretti",
        "Nina Fischer",
        "Paul Lambert",
    )

    CITIES = (
        "Lausanne",
        "Geneve",
        "Zurich",
        "Bern",
        "Lugano",
        "Fribourg",
        "Neuchatel",
        "Sion",
        "Winterthur",
        "Bellinzona",
    )

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.generator = DatasetGenerator()
        self.validator = DatasetValidator()

    def build(self) -> dict[str, list[DatasetSample]]:
        rng = random.Random(self.seed)

        # Create unique person/city combinations.
        combinations = [
            (person, city) for person in self.PERSONS for city in self.CITIES
        ]

        rng.shuffle(combinations)

        # Split combinations before language expansion.
        train_pairs = combinations[:70]
        validation_pairs = combinations[70:85]
        test_pairs = combinations[85:]

        groups = {
            "train": train_pairs,
            "validation": validation_pairs,
            "test": test_pairs,
        }

        datasets = {}

        for split, pairs in groups.items():
            samples = []

            for index, (person, city) in enumerate(pairs):
                for language in self.LANGUAGES:
                    sample = self.generator.generate(
                        language=language,
                        person=person,
                        city=city,
                    )

                    sample = replace(
                        sample,
                        id=f"{split}-{index:04d}-{language}",
                    )

                    samples.append(sample)

            self.validator.validate_dataset(samples)
            datasets[split] = samples

        return datasets

    def build_v2(self) -> dict[str, list[DatasetSample]]:
        """Build multilingual samples using the template registry."""
        rng = random.Random(self.seed)
        registry = TemplateRegistry()

        combinations = [
            (person, city) for person in self.PERSONS for city in self.CITIES
        ]
        rng.shuffle(combinations)

        groups = {
            "train": combinations[:70],
            "validation": combinations[70:85],
            "test": combinations[85:],
        }

        datasets = {}

        for split, pairs in groups.items():
            samples = []

            for index, (person, city) in enumerate(pairs):
                for language in self.LANGUAGES:
                    templates = registry.list_templates(language)

                    for template in templates:
                        text, entities = registry.render(
                            template.id,
                            {
                                "PERSON": person,
                                "CITY": city,
                            },
                        )

                        samples.append(
                            DatasetSample(
                                id=f"{split}-{index:04d}-{template.id}",
                                language=language,
                                text=text,
                                entities=entities,
                            )
                        )

            self.validator.validate_dataset(samples)
            datasets[split] = samples

        return datasets

    def build_v3(self) -> dict[str, list[DatasetSample]]:
        """Build identity-disjoint multilingual datasets."""
        registry = TemplateRegistry()
        strategy = DatasetSplitStrategy(seed=self.seed)

        identity_splits = strategy.split(list(self.PERSONS))

        groups = {
            "train": identity_splits.train,
            "validation": identity_splits.validation,
            "test": identity_splits.test,
        }

        datasets = {}

        for split, persons in groups.items():
            samples = []

            for person_index, person in enumerate(persons):
                for city_index, city in enumerate(self.CITIES):
                    for language in self.LANGUAGES:
                        templates = registry.list_templates(language)

                        for template in templates:
                            text, entities = registry.render(
                                template.id,
                                {
                                    "PERSON": person,
                                    "CITY": city,
                                },
                            )

                            sample = DatasetSample(
                                id=(
                                    f"{split}-{person_index:04d}-"
                                    f"{city_index:04d}-{template.id}"
                                ),
                                language=language,
                                text=text,
                                entities=entities,
                            )

                            samples.append(sample)

            self.validator.validate_dataset(samples)
            datasets[split] = samples

        return datasets

    def build_v4(self) -> dict[str, list[DatasetSample]]:
        """Build multilingual datasets with synthetic identifiers."""
        registry = ExtendedTemplateRegistry()
        provider = SyntheticValueProvider(seed=self.seed)
        strategy = DatasetSplitStrategy(seed=self.seed)

        identity_splits = strategy.split(list(self.PERSONS))

        groups = {
            "train": identity_splits.train,
            "validation": identity_splits.validation,
            "test": identity_splits.test,
        }

        identity_indices = {
            person: index for index, person in enumerate(sorted(self.PERSONS))
        }

        datasets = {}

        for split, persons in groups.items():
            samples = []

            for person in persons:
                person_index = identity_indices[person]

                for city_index, city in enumerate(self.CITIES):
                    values = provider.generate(
                        person=person,
                        city=city,
                        index=person_index,
                    )

                    for language in self.LANGUAGES:
                        templates = registry.list_templates(language)

                        for template in templates:
                            if template.context == "negative":
                                continue

                            text, entities = registry.render(
                                template.id,
                                values,
                            )

                            samples.append(
                                DatasetSample(
                                    id=(
                                        f"{split}-{person_index:04d}-"
                                        f"{city_index:04d}-{template.id}"
                                    ),
                                    language=language,
                                    text=text,
                                    entities=entities,
                                )
                            )

            # Include each negative template only once in training.
            if split == "train":
                for template in registry.list_templates():
                    if template.context != "negative":
                        continue

                    text, entities = registry.render(template.id, {})

                    samples.append(
                        DatasetSample(
                            id=f"{split}-negative-{template.id}",
                            language=template.language,
                            text=text,
                            entities=entities,
                        )
                    )

            self.validator.validate_dataset(samples)
            datasets[split] = samples

        return datasets

    def build_v5(self) -> dict[str, list[DatasetSample]]:
        """Build a comprehensive synthetic dataset with expanded Swiss labels."""
        registry = ComprehensiveTemplateRegistry()
        provider = SyntheticValueProvider(seed=self.seed)
        strategy = DatasetSplitStrategy(seed=self.seed)
        identity_splits = strategy.split(list(self.PERSONS))

        datasets: dict[str, list[DatasetSample]] = {}
        split_groups = {
            "train": identity_splits.train,
            "validation": identity_splits.validation,
            "test": identity_splits.test,
        }
        for split, persons in split_groups.items():
            samples = []
            for person_index, person in enumerate(persons):
                for city_index, city in enumerate(self.CITIES):
                    values = provider.generate(
                        person=person,
                        city=city,
                        index=person_index * len(self.CITIES) + city_index,
                    )
                    for language in self.LANGUAGES:
                        for template in registry.list_templates(language):
                            try:
                                text, entities = registry.render(template.id, values)
                            except ValueError:
                                continue

                            samples.append(
                                DatasetSample(
                                    id=(
                                        f"{split}-{person_index:04d}-"
                                        f"{city_index:04d}-{template.id}"
                                    ),
                                    language=language,
                                    text=text,
                                    entities=entities,
                                )
                            )

            self.validator.validate_dataset(samples)
            datasets[split] = samples

        return datasets

    def build_v6(self) -> dict[str, list[DatasetSample]]:
        """Build the four-language v0.3 dataset without changing older datasets."""
        registry = MultilingualTemplateRegistry()
        provider = SyntheticValueProvider(seed=self.seed)
        splits = DatasetSplitStrategy(seed=self.seed).split(list(self.PERSONS))
        groups = {
            "train": splits.train,
            "validation": splits.validation,
            "test": splits.test,
        }
        negatives = {
            "train": {
                "en": "The word Lausanne appears as a geographical example.",
                "fr": "Le mot Lausanne apparaît comme exemple géographique.",
                "de": "Das Wort Lausanne erscheint als geografisches Beispiel.",
                "it": "La parola Losanna appare come esempio geografico.",
            },
            "validation": {
                "en": "The report describes a lake and a mountain.",
                "fr": "Le rapport décrit un lac et une montagne.",
                "de": "Der Bericht beschreibt einen See und einen Berg.",
                "it": "Il rapporto descrive un lago e una montagna.",
            },
            "test": {
                "en": "No personal details are present in this document.",
                "fr": "Ce document ne contient aucune donnée personnelle.",
                "de": "Dieses Dokument enthält keine persönlichen Angaben.",
                "it": "Questo documento non contiene dati personali.",
            },
        }
        indices = {person: i for i, person in enumerate(sorted(self.PERSONS))}
        datasets = {}
        for split, persons in groups.items():
            samples = []
            for person in persons:
                person_index = indices[person]
                for city_index, city in enumerate(self.CITIES):
                    values = provider.generate(
                        person=person,
                        city=city,
                        index=person_index * len(self.CITIES) + city_index,
                    )
                    for language in (*self.LANGUAGES, "en"):
                        for template in registry.list_templates(language):
                            text, entities = registry.render(template.id, values)
                            samples.append(
                                DatasetSample(
                                    id=f"{split}-{person_index:04d}-{city_index:04d}-{template.id}",
                                    language=language,
                                    text=text,
                                    entities=entities,
                                )
                            )
            for language, text in negatives[split].items():
                samples.append(
                    DatasetSample(
                        id=f"{split}-v6-negative-{language}",
                        language=language,
                        text=text,
                        entities=(),
                    )
                )
            self.validator.validate_dataset(samples)
            datasets[split] = samples
        return datasets

    def export(self, output_dir: Path) -> None:
        datasets = self.build()

        for split, samples in datasets.items():
            self.generator.save_jsonl(
                samples,
                output_dir / f"{split}.jsonl",
            )
