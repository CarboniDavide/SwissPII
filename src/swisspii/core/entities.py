from dataclasses import dataclass


@dataclass(frozen=True)
class PIIEntity:
    type: str
    value: str
    start: int
    end: int
    confidence: float | None = None
    is_valid: bool | None = None
