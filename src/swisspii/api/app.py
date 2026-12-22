import os
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from swisspii.api.multipart import read_pdf_upload
from swisspii.core.engine import PIIEngine
from swisspii.detectors.base import BaseDetector
from swisspii.detectors.regex_detector import RegexDetector
from swisspii.documents.analyzer import DocumentAnalyzer
from swisspii.documents.models import DocumentError, DocumentLimits


class WarningResponse(BaseModel):
    page: int
    code: str


class EntityResponse(BaseModel):
    label: str
    start: int
    end: int
    page: int
    boxes: list[tuple[float, float, float, float]]
    mapped: bool
    source: Literal["text", "ocr"]


class PageResponse(BaseModel):
    page: int
    width: float
    height: float
    rotation: int
    source: Literal["text", "ocr"] | None
    status: Literal["completed", "incomplete"]
    characters: int
    warnings: tuple[str, ...]


class AnalysisResponse(BaseModel):
    status: Literal["completed", "partial", "failed"]
    pages: int
    page_details: list[PageResponse]
    entities: list[EntityResponse]
    warnings: list[WarningResponse]


class ErrorResponse(BaseModel):
    code: str = Field(examples=["INVALID_PDF"])
    message: str = Field(examples=["Invalid or unsupported PDF."])


_SUCCESS_EXAMPLE = {
    "status": "completed",
    "pages": 1,
    "page_details": [
        {
            "page": 1,
            "width": 595,
            "height": 842,
            "rotation": 0,
            "source": "text",
            "status": "completed",
            "characters": 7,
            "warnings": [],
        }
    ],
    "entities": [
        {
            "label": "EMAIL",
            "start": 0,
            "end": 7,
            "page": 1,
            "boxes": [[72, 120, 110, 135]],
            "mapped": True,
            "source": "text",
        }
    ],
    "warnings": [],
}


def _default_engine() -> PIIEngine:
    model_path = os.environ.get("SWISSPII_NEURAL_MODEL_PATH")
    mode = os.environ.get("SWISSPII_DETECTION_MODE")
    if mode is None:
        mode = "both" if model_path is not None else "regex"
    if mode not in {"regex", "neural", "both"}:
        raise ValueError("SWISSPII_DETECTION_MODE must be regex, neural, or both")

    detectors: list[BaseDetector] = []
    if mode in {"regex", "both"}:
        detectors.append(RegexDetector())
    if mode in {"neural", "both"}:
        if model_path is None or not model_path.strip():
            raise ValueError("SWISSPII_NEURAL_MODEL_PATH must not be empty")
        try:
            from swisspii.detectors.neural_adapter import NeuralDetectorAdapter
            from swisspii.ml.neural_detector import NeuralNERDetector
        except ModuleNotFoundError as error:
            if error.name not in {"torch", "transformers"}:
                raise
            raise RuntimeError(
                "Neural detection requires torch and transformers"
            ) from error
        detectors.append(NeuralDetectorAdapter(NeuralNERDetector(model_path)))
    return PIIEngine(detectors)


def create_app(
    engine: PIIEngine | None = None,
    limits: DocumentLimits | None = None,
    analyzer: DocumentAnalyzer | None = None,
) -> FastAPI:
    """Create the optional API with an injectable existing engine."""
    if analyzer is not None and (engine is not None or limits is not None):
        raise ValueError("Provide either an analyzer or an engine and limits")
    service = analyzer or DocumentAnalyzer(
        engine=engine if engine is not None else _default_engine(),
        limits=limits,
    )
    application = FastAPI(
        title="SwissPII document API",
        version="0.1.0",
        description="Experimental local PDF analysis. Not production-ready.",
        docs_url=None,
        redoc_url=None,
    )

    @application.exception_handler(DocumentError)
    async def document_error_handler(
        request: Request, exc: DocumentError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=exc.http_status,
            content={"code": exc.code, "message": exc.message},
            headers={"Cache-Control": "no-store"},
        )

    @application.post(
        "/api/v1/documents/analyze",
        response_model=AnalysisResponse,
        responses={
            200: {
                "description": "Completed or partially analyzed PDF.",
                "content": {"application/json": {"example": _SUCCESS_EXAMPLE}},
            },
            400: {
                "model": ErrorResponse,
                "description": "Malformed multipart request.",
            },
            413: {
                "model": ErrorResponse,
                "description": "File or page limit exceeded.",
            },
            415: {"model": ErrorResponse, "description": "Unsupported media type."},
            422: {
                "model": ErrorResponse,
                "description": "Invalid or encrypted PDF.",
                "content": {
                    "application/json": {
                        "example": {
                            "code": "INVALID_PDF",
                            "message": "Invalid or unsupported PDF.",
                        }
                    }
                },
            },
            503: {
                "model": AnalysisResponse,
                "description": "No page could be analyzed.",
                "content": {
                    "application/json": {
                        "example": {
                            "status": "failed",
                            "pages": 1,
                            "page_details": [
                                {
                                    "page": 1,
                                    "width": 595,
                                    "height": 842,
                                    "rotation": 0,
                                    "source": None,
                                    "status": "incomplete",
                                    "characters": 0,
                                    "warnings": ["OCR_UNAVAILABLE"],
                                }
                            ],
                            "entities": [],
                            "warnings": [{"page": 1, "code": "OCR_UNAVAILABLE"}],
                        }
                    }
                },
            },
        },
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {
                    "multipart/form-data": {
                        "schema": {
                            "type": "object",
                            "required": ["file"],
                            "properties": {
                                "file": {"type": "string", "format": "binary"}
                            },
                        },
                        "encoding": {"file": {"contentType": "application/pdf"}},
                        "example": {"file": "(binary PDF file)"},
                    }
                },
            }
        },
    )
    async def analyze_document(request: Request) -> JSONResponse:
        data = await read_pdf_upload(request, service.limits.max_bytes)
        result = await run_in_threadpool(service.analyze, data)
        return JSONResponse(
            content=jsonable_encoder(result),
            status_code=503 if result["status"] == "failed" else 200,
            headers={"Cache-Control": "no-store"},
        )

    return application


app = create_app()
