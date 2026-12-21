import csv
import io
import math
import subprocess
from collections.abc import Callable

import pymupdf

from swisspii.documents.models import Box, DocumentLimits, ExtractedPage, PageError


class TesseractOCR:
    """OCR rendered pages locally using stdin and TSV on stdout."""

    LANGUAGES = ("fra", "deu", "ita", "eng")

    def __init__(
        self,
        limits: DocumentLimits,
        run: Callable[..., subprocess.CompletedProcess[bytes]] = subprocess.run,
    ):
        self.limits = limits
        self._run = run

    def _invoke(self, args: list[str], data: bytes | None = None) -> bytes:
        try:
            result = self._run(
                args,
                input=data,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=self.limits.ocr_timeout_seconds,
                check=False,
            )
        except (FileNotFoundError, PermissionError) as exc:
            raise PageError("OCR_UNAVAILABLE") from exc
        except subprocess.TimeoutExpired as exc:
            raise PageError("OCR_TIMEOUT") from exc
        except OSError as exc:
            raise PageError("OCR_FAILED") from exc
        if result.returncode:
            raise PageError("OCR_FAILED")
        return result.stdout

    def extract(self, page: pymupdf.Page) -> ExtractedPage:
        languages = self._invoke(["tesseract", "--list-langs"]).decode(
            "utf-8", errors="replace"
        )
        if not set(self.LANGUAGES).issubset(languages.splitlines()):
            raise PageError("OCR_LANGUAGES_UNAVAILABLE")

        scale = self.limits.ocr_dpi / 72
        width = math.ceil(page.rect.width * scale)
        height = math.ceil(page.rect.height * scale)
        if width <= 0 or height <= 0 or width * height > self.limits.max_pixels:
            raise PageError("PAGE_RENDER_LIMIT")

        pixmap = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
        raw = self._invoke(
            [
                "tesseract",
                "stdin",
                "stdout",
                "-l",
                "+".join(self.LANGUAGES),
                "--dpi",
                str(self.limits.ocr_dpi),
                "tsv",
            ],
            pixmap.tobytes("png"),
        )
        try:
            rows = csv.DictReader(io.StringIO(raw.decode("utf-8")), delimiter="\t")
            return self._build_page(rows, page.rect, pixmap.width, pixmap.height)
        except (UnicodeDecodeError, KeyError, TypeError, ValueError, csv.Error) as exc:
            raise PageError("OCR_INVALID_OUTPUT") from exc

    def _build_page(
        self,
        rows: csv.DictReader,
        page_rect: pymupdf.Rect,
        pixel_width: int,
        pixel_height: int,
    ) -> ExtractedPage:
        pieces: list[str] = []
        boxes: list[Box | None] = []
        previous_line: tuple[str, ...] | None = None
        for row in rows:
            if row["level"] != "5":
                continue
            word = row["text"].strip()
            if not word:
                continue
            line = tuple(
                row[key] for key in ("page_num", "block_num", "par_num", "line_num")
            )
            left = int(row["left"])
            top = int(row["top"])
            right = left + int(row["width"])
            bottom = top + int(row["height"])
            if not (
                0 <= left < right <= pixel_width and 0 <= top < bottom <= pixel_height
            ):
                raise ValueError("Invalid OCR coordinates")
            box = (
                page_rect.x0 + left * page_rect.width / pixel_width,
                page_rect.y0 + top * page_rect.height / pixel_height,
                page_rect.x0 + right * page_rect.width / pixel_width,
                page_rect.y0 + bottom * page_rect.height / pixel_height,
            )
            if pieces:
                pieces.append(" " if line == previous_line else "\n")
                boxes.append(None)
            pieces.append(word)
            boxes.extend([box] * len(word))
            if len(boxes) > self.limits.max_page_characters:
                raise PageError("PAGE_TEXT_LIMIT")
            previous_line = line
        return ExtractedPage("".join(pieces), tuple(boxes), "ocr")
