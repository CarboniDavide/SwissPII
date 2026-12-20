import random
from dataclasses import dataclass


@dataclass(frozen=True)
class DatasetSplits:
    train: tuple[str, ...]
    validation: tuple[str, ...]
    test: tuple[str, ...]


class DatasetSplitStrategy:
    """Create deterministic, identity-disjoint dataset splits."""

    def __init__(self, seed: int = 42):
        self.seed = seed

    def split(self, identities: list[str]) -> DatasetSplits:
        if len(identities) < 3:
            raise ValueError("At least 3 identities are required")

        if len(identities) != len(set(identities)):
            raise ValueError("Duplicate identities are not allowed")

        if any(not isinstance(name, str) or not name.strip() for name in identities):
            raise ValueError("Invalid identity")

        shuffled = sorted(identities)
        random.Random(self.seed).shuffle(shuffled)

        total = len(shuffled)

        validation_count = max(1, round(total * 0.15))
        test_count = max(1, round(total * 0.15))
        train_count = total - validation_count - test_count

        return DatasetSplits(
            train=tuple(shuffled[:train_count]),
            validation=tuple(shuffled[train_count : train_count + validation_count]),
            test=tuple(shuffled[train_count + validation_count :]),
        )
