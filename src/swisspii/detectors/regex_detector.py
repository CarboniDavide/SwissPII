import re

from swisspii.core.entities import PIIEntity
from swisspii.detectors.base import BaseDetector
from swisspii.validators.swiss_validator import SwissValidator


class RegexDetector(BaseDetector):
    PATTERNS = {
        "EMAIL": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "AHV_AVS": re.compile(r"(?<!\d)756(?:\.\d{4}\.\d{4}\.\d{2}|\d{10})(?!\d)"),
        "UID": re.compile(
            r"(?<![A-Za-z0-9])CHE[-\s.]?\d{3}[-.\s]?\d{3}[-.\s]?\d{3}(?![A-Za-z0-9])",
            re.IGNORECASE,
        ),
        "IBAN": re.compile(
            r"(?<![A-Za-z0-9])CH\d{2}[ ]?\d{4}[ ]?\d{4}[ ]?\d{4}[ ]?\d{4}[ ]?\d{1}(?![A-Za-z0-9])",
            re.IGNORECASE,
        ),
        "PHONE": re.compile(
            r"(?<!\d)(?:"
            r"\+41\s?[1-9]\d(?:[ .-]?\d){7}"
            r"|0041\s?[1-9]\d(?:[ .-]?\d){7}"
            r"|0[1-9]\d{8}"
            r")(?!\d)",
        ),
        "POSTAL_CODE": re.compile(r"(?<!\d)(?:[12]\d{3}|[3-9]\d{3})(?!\d)"),
        "CANTON": re.compile(
            r"(?<![A-Za-z])(?:ZH|BE|LU|UR|SZ|OW|NW|GL|ZG|FR|SO|BS|BL|SH|AR|AI|SG|GR|AG|TG|TI|VD|VS|NE|GE|JU)(?![A-Za-z])"
        ),
        "DATE": re.compile(
            r"(?<!\d)(?:\d{1,2}[./-]\d{1,2}[./-]\d{4}"
            r"|(?:19|20)\d{2}[./-]\d{1,2}[./-]\d{1,2})(?!\d)"
        ),
        "STREET": re.compile(
            r"(?<![\w])(?:[A-ZÄÖÜÀ-Ÿ][\wÀ-ÿ'’ -]*?"
            r"\s(?:[Ss]trasse|[Ss]traße|[Rr]ue|[Vv]ia|[Aa]venue|[Cc]orso|[Rr]oute)"
            r"|\b(?:Rue|Via|Strasse|Straße|Route|Corso|Avenue)\b\s"
            r"[A-ZÄÖÜÀ-Ÿ][\wÀ-ÿ'’ -]*\b)\s+\d+[A-Za-z]?",
            re.UNICODE,
        ),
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
                elif entity_type == "UID":
                    is_valid = self.validator.validate_uid(value)
                elif entity_type == "IBAN":
                    is_valid = self.validator.validate_iban(value)
                elif entity_type == "PHONE":
                    is_valid = self.validator.validate_phone(value)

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
