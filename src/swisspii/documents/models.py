from dataclasses import dataclass
from typing import Literal

Box = tuple[float, float, float, float]
Source = Literal["text", "ocr"]


@dataclass(frozen=True)
class ExtractedPage:
    text: str
    character_boxes: tuple[Box | None, ...]
    source: Source

    def __post_init__(self) -> None:
        if len(self.text) != len(self.character_boxes):
            raise ValueError("Text and coordinate lengths differ")


@dataclass(frozen=True)
class DocumentLimits:
    max_bytes: int = 20 * 1024 * 1024
    max_pages: int = 100
    max_pixels: int = 20_000_000
    max_page_characters: int = 100_000
    ocr_timeout_seconds: float = 30.0
    ocr_dpi: int = 200

    def __post_init__(self) -> None:
        if (
            min(
                self.max_bytes,
                self.max_pages,
                self.max_pixels,
                self.max_page_characters,
                self.ocr_timeout_seconds,
                self.ocr_dpi,
            )
            <= 0
        ):
            raise ValueError("Document limits must be positive")


class DocumentError(Exception):
    """A safe, non-content-bearing document processing error."""

    def __init__(self, code: str, message: str, http_status: int):
        super().__init__(message)
        self.code = code
        self.message = message
        self.http_status = http_status


class PageError(Exception):
    """A safe, non-content-bearing page processing error."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code
