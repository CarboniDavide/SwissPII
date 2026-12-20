from abc import ABC, abstractmethod

from swisspii.core.entities import PIIEntity


class BaseDetector(ABC):
    @abstractmethod
    def detect(self, text: str) -> list[PIIEntity]:
        """Detect personal information in text."""
        pass
