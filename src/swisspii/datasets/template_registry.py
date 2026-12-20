from dataclasses import dataclass
from string import Formatter

from swisspii.core.labels import EntityLabel
from swisspii.datasets.generator import DatasetEntity


@dataclass(frozen=True)
class TextTemplate:
    id: str
    language: str
    context: str
    pattern: str


class TemplateRegistry:
    """Registry and renderer for annotated multilingual templates."""

    TEMPLATES = (
        TextTemplate(
            "fr-admin-001",
            "fr",
            "administrative",
            "Le dossier de {PERSON} a été transmis à {CITY}.",
        ),
        TextTemplate(
            "fr-contract-001",
            "fr",
            "contract",
            "Le contrat concerne {PERSON}, domicilié à {CITY}.",
        ),
        TextTemplate(
            "de-work-001",
            "de",
            "professional",
            "{PERSON} arbeitet in {CITY}.",
        ),
        TextTemplate(
            "de-admin-001",
            "de",
            "administrative",
            "Die Unterlagen von {PERSON} wurden nach {CITY} gesendet.",
        ),
        TextTemplate(
            "it-admin-001",
            "it",
            "administrative",
            "Il fascicolo di {PERSON} è stato trasmesso a {CITY}.",
        ),
        TextTemplate(
            "it-contract-001",
            "it",
            "contract",
            "Il contratto riguarda {PERSON}, domiciliato a {CITY}.",
        ),
    )

    def __init__(self):
        self._templates = {template.id: template for template in self.TEMPLATES}

    def get(self, template_id: str) -> TextTemplate:
        return self._templates[template_id]

    def list_templates(self, language: str | None = None) -> list[TextTemplate]:
        templates = list(self._templates.values())

        if language is not None:
            templates = [
                template for template in templates if template.language == language
            ]

        return templates

    def render(
        self,
        template_id: str,
        values: dict[str, str],
    ) -> tuple[str, tuple[DatasetEntity, ...]]:
        template = self.get(template_id)
        formatter = Formatter()

        text_parts = []
        entities = []
        offset = 0

        for literal, field_name, format_spec, conversion in formatter.parse(
            template.pattern
        ):
            text_parts.append(literal)
            offset += len(literal)

            if field_name is None:
                continue

            if field_name not in EntityLabel.__members__:
                raise ValueError(f"Unknown entity label: {field_name}")

            if field_name not in values:
                raise ValueError(f"Missing value: {field_name}")

            if format_spec or conversion:
                raise ValueError("Format specifications are not supported")

            value = values[field_name]

            if not isinstance(value, str) or not value:
                raise ValueError("Entity values must be non-empty strings")

            start = offset
            text_parts.append(value)
            offset += len(value)

            entities.append(
                DatasetEntity(
                    label=EntityLabel[field_name],
                    start=start,
                    end=offset,
                )
            )

        return "".join(text_parts), tuple(entities)
