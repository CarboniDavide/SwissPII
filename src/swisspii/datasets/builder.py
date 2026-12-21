from swisspii.datasets.generator import DatasetSample
from swisspii.datasets.multilingual_templates import MultilingualTemplateRegistry
from swisspii.datasets.split_strategy import DatasetSplitStrategy
from swisspii.datasets.validator import DatasetValidator
from swisspii.datasets.value_provider import SyntheticValueProvider


class SyntheticDatasetBuilder:
    """Build reproducible multilingual synthetic NER datasets."""

    LANGUAGES = ("fr", "de", "it")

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
        self.validator = DatasetValidator()

    def build(self) -> dict[str, list[DatasetSample]]:
        """Build the four-language v0.3 dataset."""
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
