import re


class SwissValidator:
    """Validation utilities for Swiss identifiers."""

    AHV_PATTERN = re.compile(r"(?:756\.\d{4}\.\d{4}\.\d{2}|756\d{10})")
    UID_PATTERN = re.compile(
        r"(?:CHE[-.\s]?)?\d{3}[.\s]?\d{3}[.\s]?\d{3}",
        re.IGNORECASE,
    )
    IBAN_PATTERN = re.compile(r"CH\d{19}", re.IGNORECASE)
    PHONE_PATTERN = re.compile(
        r"(?:\+41|0041|0)\s?(?:[1-9]\d)\s?\d{3}\s?\d{2}\s?\d{2}",
    )
    POSTAL_CODE_PATTERN = re.compile(r"(?<!\d)\d{4}(?!\d)")
    SWISS_DATE_PATTERN = re.compile(
        r"(?:\d{1,2}[./-]\d{1,2}[./-]\d{4}"
        r"|(?:19|20)\d{2}[./-]\d{1,2}[./-]\d{1,2})"
    )

    @classmethod
    def validate_ahv(cls, value: str) -> bool:
        """Check AHV format, prefix and EAN-13 checksum."""
        if not isinstance(value, str):
            return False

        if cls.AHV_PATTERN.fullmatch(value) is None:
            return False

        digits = value.replace(".", "")

        total = sum(
            int(digit) * (1 if index % 2 == 0 else 3)
            for index, digit in enumerate(digits[:12])
        )

        check_digit = (10 - total % 10) % 10

        return check_digit == int(digits[12])

    @classmethod
    def validate_uid(cls, value: str) -> bool:
        """Validate the format and MOD11 checksum of a Swiss UID."""
        if not isinstance(value, str):
            return False

        normalized = re.sub(r"[\s.-]", "", value).upper()
        if not normalized.startswith("CHE"):
            return False

        digits = normalized[3:]
        if len(digits) != 9 or not digits.isdigit():
            return False

        weights = (5, 4, 3, 2, 7, 6, 5, 4)
        weighted_sum = sum(
            int(digit) * weight
            for digit, weight in zip(digits[:8], weights, strict=True)
        )
        remainder = weighted_sum % 11
        check_digit = (11 - remainder) % 11
        if check_digit == 10:
            check_digit = 0

        return check_digit == int(digits[8])

    @classmethod
    def validate_iban(cls, value: str) -> bool:
        """Validate an IBAN with length, country and ISO 13616 checksum."""
        if not isinstance(value, str):
            return False

        normalized = re.sub(r"\s+", "", value).upper()
        if cls.IBAN_PATTERN.fullmatch(normalized) is None:
            return False

        rearranged = normalized[4:] + normalized[:4]
        numeric = "".join(
            str(ord(character) - ord("A") + 10) if character.isalpha() else character
            for character in rearranged
        )
        return int(numeric) % 97 == 1

    @classmethod
    def validate_phone(cls, value: str) -> bool:
        if not isinstance(value, str):
            return False

        normalized = re.sub(r"[.\s()-]", "", value)
        if normalized.startswith("+41"):
            national = "0" + normalized[3:]
        elif normalized.startswith("0041"):
            national = "0" + normalized[4:]
        else:
            national = normalized

        return bool(re.fullmatch(r"0[1-9]\d{8}", national))
