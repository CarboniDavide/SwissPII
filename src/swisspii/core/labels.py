from enum import StrEnum


class EntityLabel(StrEnum):
    """Canonical entity labels supported by SwissPII."""

    PERSON = "PERSON"
    ADDRESS = "ADDRESS"
    STREET = "STREET"
    POSTAL_CODE = "POSTAL_CODE"
    CITY = "CITY"
    CANTON = "CANTON"

    EMAIL = "EMAIL"
    PHONE = "PHONE"

    AHV_AVS = "AHV_AVS"
    UID = "UID"
    IBAN = "IBAN"

    ORGANIZATION = "ORGANIZATION"
    DATE = "DATE"
