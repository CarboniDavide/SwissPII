import random

from swisspii.core.labels import EntityLabel


class SyntheticValueProvider:
    """Generate deterministic synthetic values for NER templates."""

    def __init__(self, seed: int = 42):
        self.seed = seed

    @staticmethod
    def _check_digit(first_twelve: str) -> int:
        total = sum(
            int(digit) * (1 if index % 2 == 0 else 3)
            for index, digit in enumerate(first_twelve)
        )
        return (10 - total % 10) % 10

    def generate_ahv(self, index: int) -> str:
        if not isinstance(index, int) or index < 0:
            raise ValueError("Index must be a non-negative integer")

        rng = random.Random(f"swisspii:{self.seed}:{index}")
        identifier = f"{rng.randrange(1_000_000_000):09d}"
        base = "756" + identifier
        digits = base + str(self._check_digit(base))

        return f"{digits[:3]}.{digits[3:7]}.{digits[7:11]}.{digits[11:]}"

    def generate_email(self, index: int) -> str:
        if not isinstance(index, int) or index < 0:
            raise ValueError("Index must be a non-negative integer")

        return f"synthetic.person{index}@example.invalid"

    def generate_uid(self, index: int) -> str:
        if not isinstance(index, int) or index < 0:
            raise ValueError("Index must be a non-negative integer")

        rng = random.Random(f"swisspii:uid:{self.seed}:{index}")
        digits = f"{rng.randrange(100_000_000, 999_999_999):09d}"
        weights = (5, 4, 3, 2, 7, 6, 5, 4)
        remainder = (
            sum(
                int(digit) * weight
                for digit, weight in zip(digits[:8], weights, strict=True)
            )
            % 11
        )
        check = (11 - remainder) % 11
        if check == 10:
            check = 0
        uid = digits[:8] + str(check)
        return f"CHE-{uid[:3]}.{uid[3:6]}.{uid[6:]}"

    def generate_iban(self, index: int) -> str:
        if not isinstance(index, int) or index < 0:
            raise ValueError("Index must be a non-negative integer")

        rng = random.Random(f"swisspii:iban:{self.seed}:{index}")
        bban = f"{rng.randrange(10**17):017d}"
        provisional = bban + "CH00"
        numeric = "".join(
            str(ord(character) - ord("A") + 10) if character.isalpha() else character
            for character in provisional
        )
        check = f"{98 - int(numeric) % 97:02d}"
        return f"CH{check}{bban}"

    def generate(
        self,
        person: str,
        city: str,
        index: int,
    ) -> dict[str, str]:
        if not isinstance(person, str) or not person.strip():
            raise ValueError("Invalid person")

        if not isinstance(city, str) or not city.strip():
            raise ValueError("Invalid city")

        return {
            EntityLabel.PERSON.value: person,
            EntityLabel.CITY.value: city,
            EntityLabel.EMAIL.value: self.generate_email(index),
            EntityLabel.AHV_AVS.value: self.generate_ahv(index),
            EntityLabel.UID.value: self.generate_uid(index),
            EntityLabel.IBAN.value: self.generate_iban(index),
            EntityLabel.PHONE.value: f"+41 79 {100 + index % 900} {10 + index % 90:02d} {index % 100:02d}",
            EntityLabel.POSTAL_CODE.value: f"{1000 + index % 800}",
            EntityLabel.CANTON.value: ("ZH", "BE", "VD", "GE", "TI", "FR")[index % 6],
            EntityLabel.DATE.value: f"{1 + index % 28:02d}.{1 + index % 12:02d}.2026",
            EntityLabel.STREET.value: (
                "Rue de Genève",
                "Bahnhofstrasse",
                "Via Pretorio",
            )[index % 3],
            EntityLabel.ORGANIZATION.value: (
                "Service cantonal synthétique",
                "Kantonaler Service",
                "Ente cantonale sintetico",
            )[index % 3],
            EntityLabel.ADDRESS.value: (
                f"{('Rue de Genève 12' if index % 3 == 0 else 'Bahnhofstrasse 8' if index % 3 == 1 else 'Via Pretorio 5')} "
                f"{1000 + index % 800} "
                f"{city}"
            ),
        }
