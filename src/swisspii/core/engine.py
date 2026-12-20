from collections.abc import Iterable

from swisspii.core.entities import PIIEntity
from swisspii.detectors.base import BaseDetector


class PIIEngine:
    """Coordinate multiple PII detectors."""

    def __init__(self, detectors: Iterable[BaseDetector]):
        self._detectors = tuple(detectors)

        if not self._detectors:
            raise ValueError("At least one detector is required")

        if not all(isinstance(detector, BaseDetector) for detector in self._detectors):
            raise TypeError("All detectors must implement BaseDetector")

    def detect(self, text: str) -> list[PIIEntity]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")

        entities = []

        for detector in self._detectors:
            entities.extend(detector.detect(text))

        return sorted(
            entities,
            key=lambda entity: (entity.start, entity.end),
        )
