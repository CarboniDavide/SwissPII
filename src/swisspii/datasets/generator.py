from dataclasses import dataclass


@dataclass(frozen=True)
class DatasetEntity:
    label: str
    start: int
    end: int


@dataclass(frozen=True)
class DatasetSample:
    id: str
    language: str
    text: str
    entities: tuple[DatasetEntity, ...]
