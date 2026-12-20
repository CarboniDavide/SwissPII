import json
from dataclasses import dataclass
from pathlib import Path

from swisspii.core.labels import EntityLabel


@dataclass(frozen=True)
class DatasetEntity:
    label: str
    start: int
    end: int


@dataclass(frozen=True)
class DatasetSample:
    id: str
    language: str
    text: str
    entities: tuple[DatasetEntity, ...]


class DatasetGenerator:
    """Generate deterministic, synthetic NER examples."""

    TEMPLATES = {
        "fr": "Le dossier de {person} est à {city}.",
        "de": "Die Akte von {person} liegt in {city}.",
        "it": "Il fascicolo di {person} si trova a {city}.",
    }

    def generate(
        self,
        language: str,
        person: str,
        city: str,
    ) -> DatasetSample:
        if language not in self.TEMPLATES:
            raise ValueError("Unsupported language")

        if not person or not city:
            raise ValueError("Entity values must not be empty")

        template = self.TEMPLATES[language]
        text = template.format(person=person, city=city)

        person_start = text.index(person)
        city_start = text.index(city)

        entities = (
            DatasetEntity(
                EntityLabel.PERSON,
                person_start,
                person_start + len(person),
            ),
            DatasetEntity(
                EntityLabel.CITY,
                city_start,
                city_start + len(city),
            ),
        )

        return DatasetSample(
            id=f"demo-{language}-001",
            language=language,
            text=text,
            entities=entities,
        )

    def save_jsonl(
        self,
        samples: list[DatasetSample],
        path: Path,
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8") as file:
            for sample in samples:
                record = {
                    "id": sample.id,
                    "language": sample.language,
                    "text": sample.text,
                    "entities": [
                        {
                            "label": entity.label,
                            "start": entity.start,
                            "end": entity.end,
                        }
                        for entity in sample.entities
                    ],
                }
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
