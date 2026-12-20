from collections.abc import Iterable

from swisspii.core.entities import PIIEntity
from swisspii.detectors.base import BaseDetector


class PIIEngine:
    """Coordinate multiple PII detectors."""

    def __init__(
        self,
        detectors: Iterable[BaseDetector],
        resolve_overlaps: bool = False,
    ):
        self._detectors = tuple(detectors)
        self.resolve_overlaps = resolve_overlaps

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

        entities.sort(
            key=lambda entity: (
                entity.start,
                -(entity.end - entity.start),
                -(entity.confidence or 0.0),
            )
        )

        if not self.resolve_overlaps:
            return entities

        resolved = []
        for entity in entities:
            overlapping = [
                selected
                for selected in resolved
                if entity.start < selected.end and selected.start < entity.end
            ]
            if overlapping:
                continue
            resolved.append(entity)

        return resolved
