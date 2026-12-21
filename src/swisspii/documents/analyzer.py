import math
import threading
from dataclasses import dataclass
from typing import Protocol

import pymupdf

from swisspii.core.engine import PIIEngine
from swisspii.documents.models import (
    Box,
    DocumentError,
    DocumentLimits,
    ExtractedPage,
    PageError,
)
from swisspii.documents.ocr import TesseractOCR

_PDF_LOCK = threading.Lock()


class OCR(Protocol):
    def extract(self, page: pymupdf.Page) -> ExtractedPage: ...


@dataclass(frozen=True)
class PageResult:
    page: int
    width: float
    height: float
    rotation: int
    source: str | None
    status: str
    characters: int
    warnings: tuple[str, ...]


class DocumentAnalyzer:
    """Analyze each PDF page without storing document contents."""

    def __init__(
        self,
        engine: PIIEngine,
        limits: DocumentLimits | None = None,
        ocr: OCR | None = None,
    ):
        self.engine = engine
        self.limits = limits or DocumentLimits()
        self.ocr = ocr or TesseractOCR(self.limits)

    def _extract_text(self, page: pymupdf.Page) -> ExtractedPage:
        parts: list[str] = []
        boxes: list[Box | None] = []
        flags = pymupdf.TEXTFLAGS_RAWDICT & ~pymupdf.TEXT_PRESERVE_IMAGES
        for block in page.get_text("rawdict", sort=True, flags=flags)["blocks"]:
            for line in block.get("lines", ()):
                if parts:
                    parts.append("\n")
                    boxes.append(None)
                for span in line["spans"]:
                    for character in span["chars"]:
                        text = character["c"]
                        x0, y0, x1, y1 = character["bbox"]
                        box: Box = (float(x0), float(y0), float(x1), float(y1))
                        parts.append(text)
                        boxes.extend([box] * len(text))
                        if len(boxes) > self.limits.max_page_characters:
                            raise PageError("PAGE_TEXT_LIMIT")
        return ExtractedPage("".join(parts), tuple(boxes), "text")

    @staticmethod
    def _normalize(page: ExtractedPage) -> ExtractedPage:
        characters: list[str] = []
        boxes: list[Box | None] = []
        for character, box in zip(page.text, page.character_boxes, strict=True):
            if character.isspace():
                if not characters:
                    continue
                normalized = "\n" if character in "\r\n" else " "
                if characters[-1] in (" ", "\n"):
                    if normalized == "\n" and characters[-1] == " ":
                        characters[-1] = "\n"
                        boxes[-1] = None
                    continue
                characters.append(normalized)
                boxes.append(None)
            else:
                characters.append(character)
                boxes.append(box)
        if characters and characters[-1] in (" ", "\n"):
            characters.pop()
            boxes.pop()
        return ExtractedPage("".join(characters), tuple(boxes), page.source)

    @staticmethod
    def _needs_ocr(page: pymupdf.Page, extracted: ExtractedPage) -> bool:
        characters = sum(character.isalnum() for character in extracted.text)
        if not characters:
            return True
        if characters >= 20:
            return False
        page_area = page.rect.width * page.rect.height
        if page_area <= 0:
            return True
        return any(
            pymupdf.Rect(image["bbox"]).intersect(page.rect).get_area()
            >= page_area * 0.5
            for image in page.get_image_info()
        )

    @staticmethod
    def _boxes(
        page: ExtractedPage, start: int, end: int, width: float, height: float
    ) -> list[Box] | None:
        boxes: list[Box] = []
        for character, box in zip(
            page.text[start:end], page.character_boxes[start:end], strict=True
        ):
            if character.isspace():
                continue
            if (
                box is None
                or not all(math.isfinite(value) for value in box)
                or not (0 <= box[0] < box[2] <= width)
                or not (0 <= box[1] < box[3] <= height)
            ):
                return None
            if not boxes or boxes[-1] != box:
                boxes.append(box)
        return boxes or None

    def analyze(self, data: bytes) -> dict:
        if len(data) > self.limits.max_bytes:
            raise DocumentError("FILE_TOO_LARGE", "PDF exceeds the size limit.", 413)
        if not data.startswith(b"%PDF-"):
            raise DocumentError("INVALID_PDF", "Invalid or unsupported PDF.", 422)

        with _PDF_LOCK:
            try:
                return self._analyze_locked(data)
            finally:
                pymupdf.TOOLS.reset_mupdf_warnings()

    def _analyze_locked(self, data: bytes) -> dict:
        pymupdf.TOOLS.mupdf_display_errors(False)
        pymupdf.TOOLS.mupdf_display_warnings(False)
        try:
            document = pymupdf.open(stream=data, filetype="pdf")
        except (pymupdf.FileDataError, pymupdf.EmptyFileError) as exc:
            raise DocumentError(
                "INVALID_PDF", "Invalid or unsupported PDF.", 422
            ) from exc

        with document:
            if (
                document.needs_pass
                or document.is_encrypted
                or document.metadata.get("encryption")
            ):
                raise DocumentError(
                    "ENCRYPTED_PDF", "Encrypted PDFs are not supported.", 422
                )
            if document.is_repaired:
                raise DocumentError(
                    "INVALID_PDF", "Corrupted PDFs are not supported.", 422
                )
            if not document.page_count:
                raise DocumentError("EMPTY_PDF", "The PDF has no pages.", 422)
            if document.page_count > self.limits.max_pages:
                raise DocumentError("PAGE_LIMIT", "PDF exceeds the page limit.", 413)

            entities = []
            pages = []
            warnings = []
            for index in range(document.page_count):
                page_number = index + 1
                try:
                    page = document.load_page(index)
                    rotation = page.rotation
                    page.set_rotation(0)
                    width, height = page.rect.width, page.rect.height
                    if not (
                        math.isfinite(width)
                        and math.isfinite(height)
                        and width > 0
                        and height > 0
                    ):
                        raise ValueError("Invalid page dimensions")
                except (RuntimeError, ValueError) as exc:
                    raise DocumentError(
                        "INVALID_PDF", "Invalid or unsupported PDF.", 422
                    ) from exc
                extracted = None
                try:
                    extracted = self._normalize(self._extract_text(page))
                    if self._needs_ocr(page, extracted):
                        extracted = self.ocr.extract(page)
                        extracted = self._normalize(extracted)
                    if not extracted.text.strip():
                        raise PageError("NO_TEXT_EXTRACTED")
                    try:
                        found = self.engine.detect(extracted.text)
                    except (
                        RuntimeError,
                        ValueError,
                        TypeError,
                        IndexError,
                        KeyError,
                    ) as exc:
                        raise PageError("DETECTION_FAILED") from exc
                    page_entities = []
                    for entity in found:
                        if (
                            not (0 <= entity.start < entity.end <= len(extracted.text))
                            or entity.value != extracted.text[entity.start : entity.end]
                        ):
                            raise PageError("INVALID_DETECTOR_SPAN")
                        boxes = self._boxes(
                            extracted, entity.start, entity.end, width, height
                        )
                        page_entities.append(
                            {
                                "label": entity.type,
                                "start": entity.start,
                                "end": entity.end,
                                "page": page_number,
                                "boxes": boxes or [],
                                "mapped": boxes is not None,
                                "source": extracted.source,
                            }
                        )
                    entities.extend(page_entities)
                    pages.append(
                        PageResult(
                            page_number,
                            width,
                            height,
                            rotation,
                            extracted.source,
                            "completed",
                            len(extracted.text),
                            (),
                        )
                    )
                except PageError as exc:
                    warnings.append({"page": page_number, "code": exc.code})
                    source = (
                        extracted.source
                        if extracted is not None
                        and exc.code
                        in (
                            "NO_TEXT_EXTRACTED",
                            "DETECTION_FAILED",
                            "INVALID_DETECTOR_SPAN",
                        )
                        else None
                    )
                    pages.append(
                        PageResult(
                            page_number,
                            width,
                            height,
                            rotation,
                            source,
                            "incomplete",
                            0,
                            (exc.code,),
                        )
                    )
                except (
                    RuntimeError,
                    ValueError,
                    TypeError,
                    IndexError,
                    KeyError,
                ) as exc:
                    # Third-party errors may contain document text and must not be logged.
                    del exc
                    warnings.append(
                        {"page": page_number, "code": "PAGE_PROCESSING_FAILED"}
                    )
                    pages.append(
                        PageResult(
                            page_number,
                            width,
                            height,
                            rotation,
                            None,
                            "incomplete",
                            0,
                            ("PAGE_PROCESSING_FAILED",),
                        )
                    )

            completed = sum(page.status == "completed" for page in pages)
            status = (
                "completed"
                if completed == len(pages)
                else "partial"
                if completed or any(w["code"] == "NO_TEXT_EXTRACTED" for w in warnings)
                else "failed"
            )
            return {
                "status": status,
                "pages": len(pages),
                "page_details": pages,
                "entities": entities,
                "warnings": warnings,
            }
