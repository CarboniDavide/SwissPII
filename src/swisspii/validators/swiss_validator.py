import re


class SwissValidator:
    """Validation utilities for Swiss identifiers."""

    AHV_PATTERN = re.compile(r"(?:756\.\d{4}\.\d{4}\.\d{2}|756\d{10})")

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
