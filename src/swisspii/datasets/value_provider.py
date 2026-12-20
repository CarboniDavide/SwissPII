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
        }
