from typing import Protocol

from swisspii.core.entities import PIIEntity
from swisspii.detectors.base import BaseDetector
from swisspii.ml.span_metrics import EntitySpan


class SpanDetector(Protocol):
    def detect(self, text: str) -> list[EntitySpan]: ...


class NeuralDetectorAdapter(BaseDetector):
    """Adapt neural entity spans to the PIIEngine contract."""

    def __init__(self, detector: SpanDetector):
        self._detector = detector

    def detect(self, text: str) -> list[PIIEntity]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")

        spans = self._detector.detect(text)
        entities = []

        for span in spans:
            if not (0 <= span.start < span.end <= len(text)):
                raise ValueError("Invalid neural entity span")

            entities.append(
                PIIEntity(
                    type=span.label,
                    value=text[span.start : span.end],
                    start=span.start,
                    end=span.end,
                    confidence=None,
                    is_valid=None,
                )
            )

        return entities
