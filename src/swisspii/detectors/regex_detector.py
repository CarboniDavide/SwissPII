import re

from swisspii.core.entities import PIIEntity
from swisspii.detectors.base import BaseDetector
from swisspii.validators.swiss_validator import SwissValidator


class RegexDetector(BaseDetector):
    PATTERNS = {
        "EMAIL": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "AHV_AVS": re.compile(r"(?<!\d)756(?:\.\d{4}\.\d{4}\.\d{2}|\d{10})(?!\d)"),
    }

    def __init__(self, validator: SwissValidator | None = None):
        self.validator = validator or SwissValidator()

    def detect(self, text: str) -> list[PIIEntity]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")

        entities = []

        for entity_type, pattern in self.PATTERNS.items():
            for match in pattern.finditer(text):
                value = match.group()

                is_valid = None

                if entity_type == "AHV_AVS":
                    is_valid = self.validator.validate_ahv(value)

                entities.append(
                    PIIEntity(
                        type=entity_type,
                        value=value,
                        start=match.start(),
                        end=match.end(),
                        is_valid=is_valid,
                    )
                )

        return sorted(
            entities,
            key=lambda entity: (entity.start, entity.end),
        )
