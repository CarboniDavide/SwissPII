import io
import subprocess
import sys
from types import SimpleNamespace

import pytest

pymupdf = pytest.importorskip("pymupdf")
pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("python_multipart")

from fastapi.testclient import TestClient  # noqa: E402

from swisspii.api.app import create_app  # noqa: E402
from swisspii.core.engine import PIIEngine  # noqa: E402
from swisspii.core.entities import PIIEntity  # noqa: E402
from swisspii.detectors.base import BaseDetector  # noqa: E402
from swisspii.detectors.regex_detector import RegexDetector  # noqa: E402
from swisspii.documents.analyzer import DocumentAnalyzer  # noqa: E402
from swisspii.documents.models import DocumentLimits, ExtractedPage, PageError  # noqa: E402
from swisspii.documents.ocr import TesseractOCR  # noqa: E402
from swisspii.ml.span_metrics import EntitySpan  # noqa: E402

EMAIL = "synthetic.person@example.invalid"


def make_pdf(pages, encrypted=False):
    document = pymupdf.open()
    for kind, rotation in pages:
        page = document.new_page(width=500, height=300)
        if kind == "text":
            page.insert_text((50, 80), f"Contact: {EMAIL}", fontsize=18)
        elif kind in ("image", "watermarked-image"):
            source = pymupdf.open()
            source_page = source.new_page(width=500, height=300)
            source_page.insert_text((35, 100), f"Contact: {EMAIL}", fontsize=22)
            image = source_page.get_pixmap(matrix=pymupdf.Matrix(3, 3)).tobytes("png")
            page.insert_image(page.rect, stream=image)
            source.close()
            if kind == "watermarked-image":
                page.insert_text((10, 20), "1", fontsize=8)
        if rotation:
            page.set_rotation(rotation)
    if encrypted:
        result = document.tobytes(
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            owner_pw="owner",
            user_pw="secret",
        )
    else:
        result = document.tobytes()
    document.close()
    return result


def client(ocr=None, limits=None):
    analyzer = DocumentAnalyzer(
        PIIEngine([RegexDetector()]),
        limits=limits,
        ocr=ocr,
    )
    return TestClient(create_app(analyzer=analyzer))


def upload(client, pdf, content_type="application/pdf"):
    return client.post(
        "/api/v1/documents/analyze",
        files={"file": ("sample.pdf", io.BytesIO(pdf), content_type)},
    )


def test_text_pdf_maps_exact_offsets_and_does_not_call_ocr():
    class NoOCR:
        def extract(self, page):
            pytest.fail("Native text must not call OCR")

    response = upload(client(ocr=NoOCR()), make_pdf([("text", 0)]))
    assert response.status_code == 200
    result = response.json()
    assert result["status"] == "completed"
    assert result["page_details"][0]["source"] == "text"
    entity = next(item for item in result["entities"] if item["label"] == "EMAIL")
    assert (entity["start"], entity["end"]) == (9, 9 + len(EMAIL))
    assert entity["mapped"] is True
    assert entity["page"] == 1
    assert entity["boxes"]
    assert all(
        0 <= x0 < x1 <= 500 and 0 <= y0 < y1 <= 300
        for x0, y0, x1, y1 in entity["boxes"]
    )
    assert response.headers["cache-control"] == "no-store"
    assert EMAIL not in response.text


def test_native_boxes_match_text_location():
    pdf = make_pdf([("text", 90)])
    response = upload(client(), pdf)
    assert response.status_code == 200
    result = response.json()
    entity = next(item for item in result["entities"] if item["label"] == "EMAIL")
    document = pymupdf.open(stream=pdf, filetype="pdf")
    reference = document[0].search_for(EMAIL)[0]
    assert all(pymupdf.Rect(box).intersects(reference) for box in entity["boxes"])
    assert result["page_details"][0]["rotation"] == 90
    document.close()


def test_cropped_rotated_pdf_uses_unrotated_cropbox_coordinates():
    document = pymupdf.open()
    page = document.new_page(width=500, height=300)
    page.insert_text((100, 120), f"Contact: {EMAIL}", fontsize=18)
    page.set_cropbox(pymupdf.Rect(50, 50, 450, 250))
    page.set_rotation(90)
    pdf = document.tobytes()
    document.close()
    response = upload(client(), pdf)
    assert response.status_code == 200
    result = response.json()
    entity = next(item for item in result["entities"] if item["label"] == "EMAIL")
    assert (
        result["page_details"][0]["width"],
        result["page_details"][0]["height"],
    ) == (
        400,
        200,
    )
    document = pymupdf.open(stream=pdf, filetype="pdf")
    reference = document[0].search_for(EMAIL)[0]
    assert entity["mapped"]
    assert all(pymupdf.Rect(box).intersects(reference) for box in entity["boxes"])
    document.close()


def test_http_adapter_uses_injected_engine():
    class Detector(BaseDetector):
        def detect(self, text):
            return [PIIEntity("PERSON", text[:7], 0, 7)]

    http = TestClient(create_app(engine=PIIEngine([Detector()])))
    response = upload(http, make_pdf([("text", 0)]))
    assert response.status_code == 200
    assert [entity["label"] for entity in response.json()["entities"]] == ["PERSON"]


def test_default_app_uses_regex_without_neural_configuration(monkeypatch):
    monkeypatch.delenv("SWISSPII_DETECTION_MODE", raising=False)
    monkeypatch.delenv("SWISSPII_NEURAL_MODEL_PATH", raising=False)
    response = upload(TestClient(create_app()), make_pdf([("text", 0)]))
    assert response.status_code == 200
    assert [entity["label"] for entity in response.json()["entities"]] == ["EMAIL"]


def test_configured_neural_detector_is_used_with_regex(monkeypatch):
    loaded_paths = []

    class FakeNeuralDetector:
        def __init__(self, path):
            loaded_paths.append(path)

        def detect(self, text):
            return [EntitySpan("PERSON", 0, 7)]

    monkeypatch.setitem(
        sys.modules,
        "swisspii.ml.neural_detector",
        SimpleNamespace(NeuralNERDetector=FakeNeuralDetector),
    )
    monkeypatch.delenv("SWISSPII_DETECTION_MODE", raising=False)
    monkeypatch.setenv("SWISSPII_NEURAL_MODEL_PATH", "/local/model")

    response = upload(TestClient(create_app()), make_pdf([("text", 0)]))
    assert response.status_code == 200
    assert loaded_paths == ["/local/model"]
    assert {entity["label"] for entity in response.json()["entities"]} == {
        "PERSON",
        "EMAIL",
    }


@pytest.mark.parametrize(
    ("mode", "expected_labels", "expected_paths"),
    [
        ("regex", {"EMAIL"}, []),
        ("neural", {"PERSON"}, ["/local/model"]),
        ("both", {"EMAIL", "PERSON"}, ["/local/model"]),
    ],
)
def test_detection_mode_selects_detectors(
    monkeypatch, mode, expected_labels, expected_paths
):
    loaded_paths = []

    class FakeNeuralDetector:
        def __init__(self, path):
            loaded_paths.append(path)

        def detect(self, text):
            return [EntitySpan("PERSON", 0, 7)]

    monkeypatch.setitem(
        sys.modules,
        "swisspii.ml.neural_detector",
        SimpleNamespace(NeuralNERDetector=FakeNeuralDetector),
    )
    monkeypatch.setenv("SWISSPII_DETECTION_MODE", mode)
    monkeypatch.setenv("SWISSPII_NEURAL_MODEL_PATH", "/local/model")

    response = upload(TestClient(create_app()), make_pdf([("text", 0)]))
    assert response.status_code == 200
    assert {
        entity["label"] for entity in response.json()["entities"]
    } == expected_labels
    assert loaded_paths == expected_paths


@pytest.mark.parametrize("mode", ["", "invalid", "REGEX"])
def test_invalid_detection_mode_is_rejected(monkeypatch, mode):
    monkeypatch.setenv("SWISSPII_DETECTION_MODE", mode)
    with pytest.raises(ValueError, match="SWISSPII_DETECTION_MODE"):
        create_app()


@pytest.mark.parametrize("mode", ["neural", "both"])
def test_neural_modes_require_a_model_path(monkeypatch, mode):
    monkeypatch.setenv("SWISSPII_DETECTION_MODE", mode)
    monkeypatch.delenv("SWISSPII_NEURAL_MODEL_PATH", raising=False)
    with pytest.raises(ValueError, match="SWISSPII_NEURAL_MODEL_PATH"):
        create_app()


def test_empty_neural_model_path_is_rejected(monkeypatch):
    monkeypatch.delenv("SWISSPII_DETECTION_MODE", raising=False)
    monkeypatch.setenv("SWISSPII_NEURAL_MODEL_PATH", " ")
    with pytest.raises(ValueError, match="SWISSPII_NEURAL_MODEL_PATH"):
        create_app()


def test_invalid_neural_checkpoint_prevents_startup(monkeypatch):
    class InvalidNeuralDetector:
        def __init__(self, path):
            raise ValueError("Invalid checkpoint")

    monkeypatch.setitem(
        sys.modules,
        "swisspii.ml.neural_detector",
        SimpleNamespace(NeuralNERDetector=InvalidNeuralDetector),
    )
    monkeypatch.delenv("SWISSPII_DETECTION_MODE", raising=False)
    monkeypatch.setenv("SWISSPII_NEURAL_MODEL_PATH", "/local/model")
    with pytest.raises(ValueError, match="Invalid checkpoint"):
        create_app()


def test_injected_engine_takes_precedence_over_neural_configuration(monkeypatch):
    monkeypatch.setenv("SWISSPII_DETECTION_MODE", "invalid")
    monkeypatch.setenv("SWISSPII_NEURAL_MODEL_PATH", " ")
    response = upload(
        TestClient(create_app(engine=PIIEngine([RegexDetector()]))),
        make_pdf([("text", 0)]),
    )
    assert response.status_code == 200
    assert [entity["label"] for entity in response.json()["entities"]] == ["EMAIL"]


def test_detector_failure_does_not_log_private_text(caplog):
    class Detector(BaseDetector):
        def detect(self, text):
            raise ValueError(f"Sensitive: {text}")

    http = TestClient(create_app(engine=PIIEngine([Detector()])))
    response = upload(http, make_pdf([("text", 0)]))
    assert response.status_code == 503
    assert response.json()["warnings"] == [{"page": 1, "code": "DETECTION_FAILED"}]
    assert response.json()["page_details"][0]["source"] == "text"
    assert EMAIL not in response.text
    assert EMAIL not in caplog.text


def test_inconsistent_detector_offsets_are_rejected():
    class Detector(BaseDetector):
        def detect(self, text):
            return [PIIEntity("PERSON", "not the source substring", 0, 7)]

    http = TestClient(create_app(engine=PIIEngine([Detector()])))
    response = upload(http, make_pdf([("text", 0)]))
    assert response.status_code == 503
    assert response.json()["warnings"] == [{"page": 1, "code": "INVALID_DETECTOR_SPAN"}]
    assert response.json()["entities"] == []


def test_short_native_text_does_not_trigger_ocr():
    class NoOCR:
        def extract(self, page):
            pytest.fail("A short native text page must not call OCR")

    document = pymupdf.open()
    document.new_page().insert_text((50, 80), "OK")
    pdf = document.tobytes()
    document.close()
    response = upload(client(ocr=NoOCR()), pdf)
    assert response.status_code == 200
    assert response.json()["page_details"][0]["source"] == "text"


def test_normalization_preserves_character_mapping_and_marks_unmapped():
    box = (1.0, 2.0, 3.0, 4.0)
    page = ExtractedPage(
        " A \r\n B  ", (None, box, None, None, None, None, box, None, None), "text"
    )
    normalized = DocumentAnalyzer._normalize(page)
    assert normalized.text == "A\nB"
    assert normalized.character_boxes == (box, None, box)
    assert DocumentAnalyzer._boxes(normalized, 0, 3, 10, 10) == [box]
    unmapped = ExtractedPage("AB", (box, None), "text")
    assert DocumentAnalyzer._boxes(unmapped, 0, 2, 10, 10) is None
    assert DocumentAnalyzer._boxes(normalized, 0, 1, 2, 10) is None


def test_scanned_page_with_small_native_watermark_still_uses_ocr():
    response = upload(client(), make_pdf([("watermarked-image", 0)]))
    assert response.status_code == 200
    assert response.json()["page_details"][0]["source"] == "ocr"
    assert any(entity["label"] == "EMAIL" for entity in response.json()["entities"])


@pytest.mark.parametrize("rotation", [0, 90])
def test_scanned_pdf_uses_real_local_ocr_with_coordinates(rotation):
    response = upload(client(), make_pdf([("image", rotation)]))
    assert response.status_code == 200, response.json()
    result = response.json()
    assert result["status"] == "completed"
    assert result["page_details"][0]["source"] == "ocr"
    assert result["page_details"][0]["rotation"] == rotation
    entity = next(item for item in result["entities"] if item["label"] == "EMAIL")
    assert entity["mapped"] is True
    assert entity["source"] == "ocr"
    assert all(
        0 <= x0 < x1 <= 500 and 0 <= y0 < y1 <= 300
        for x0, y0, x1, y1 in entity["boxes"]
    )
    assert all(30 <= x0 and 50 <= y0 < y1 <= 140 for x0, y0, x1, y1 in entity["boxes"])


def test_unmapped_entity_is_explicit_in_http_response():
    class UnmappedOCR:
        def extract(self, page):
            return ExtractedPage(EMAIL, (None,) * len(EMAIL), "ocr")

    response = upload(client(ocr=UnmappedOCR()), make_pdf([("image", 0)]))
    assert response.status_code == 200
    entity = next(
        item for item in response.json()["entities"] if item["label"] == "EMAIL"
    )
    assert entity["mapped"] is False
    assert entity["boxes"] == []


def test_mixed_pdf_analyzes_each_page_using_its_own_method():
    response = upload(client(), make_pdf([("text", 0), ("image", 0)]))
    assert response.status_code == 200
    result = response.json()
    assert result["status"] == "completed"
    assert [page["source"] for page in result["page_details"]] == ["text", "ocr"]
    assert {
        entity["page"] for entity in result["entities"] if entity["label"] == "EMAIL"
    } == {1, 2}


def test_real_ocr_handles_french_german_and_italian_pages():
    document = pymupdf.open()
    phrases = (
        f"Veuillez écrire à {EMAIL}",
        f"Bitte schreiben Sie an {EMAIL}",
        f"Scrivere a {EMAIL}",
    )
    for text in phrases:
        source = pymupdf.open()
        page = source.new_page(width=700, height=180)
        page.insert_text((20, 75), text, fontsize=19)
        image = page.get_pixmap(matrix=pymupdf.Matrix(3, 3)).tobytes("png")
        document.new_page(width=700, height=180).insert_image(
            pymupdf.Rect(0, 0, 700, 180), stream=image
        )
        source.close()
    pdf = document.tobytes()
    document.close()
    response = upload(client(), pdf)
    assert response.status_code == 200
    result = response.json()
    assert result["status"] == "completed"
    assert all(page["source"] == "ocr" for page in result["page_details"])
    assert {
        entity["page"] for entity in result["entities"] if entity["label"] == "EMAIL"
    } == {1, 2, 3}


def test_ocr_failure_is_reported_as_partial_or_unavailable():
    class FailingOCR:
        def extract(self, page):
            raise PageError("OCR_UNAVAILABLE")

    http = client(ocr=FailingOCR())
    partial = upload(http, make_pdf([("text", 0), ("image", 0)]))
    assert partial.status_code == 200
    assert partial.json()["status"] == "partial"
    assert partial.json()["warnings"] == [{"page": 2, "code": "OCR_UNAVAILABLE"}]
    failed = upload(http, make_pdf([("image", 0)]))
    assert failed.status_code == 503
    assert failed.json()["status"] == "failed"


def test_empty_page_is_not_reported_as_completed():
    response = upload(client(), make_pdf([("empty", 0)]))
    assert response.status_code == 200
    assert response.json()["status"] == "partial"
    assert response.json()["page_details"][0]["source"] == "ocr"
    assert response.json()["warnings"] == [{"page": 1, "code": "NO_TEXT_EXTRACTED"}]


@pytest.mark.parametrize(
    ("pdf", "media_type", "status", "code"),
    [
        (b"not a pdf", "application/pdf", 422, "INVALID_PDF"),
        (b"%PDF-1.7\nbroken", "application/pdf", 422, "INVALID_PDF"),
        (b"anything", "text/plain", 415, "UNSUPPORTED_MEDIA_TYPE"),
    ],
)
def test_invalid_input_rejected(pdf, media_type, status, code):
    response = upload(client(), pdf, media_type)
    assert response.status_code == status
    assert response.json()["code"] == code


def test_encrypted_pdf_and_limits_rejected():
    response = upload(client(), make_pdf([("text", 0)], encrypted=True))
    assert response.status_code == 422
    assert response.json()["code"] == "ENCRYPTED_PDF"
    response = upload(
        client(limits=DocumentLimits(max_pages=1)), make_pdf([("text", 0), ("text", 0)])
    )
    assert response.status_code == 413
    assert response.json()["code"] == "PAGE_LIMIT"
    response = upload(
        client(limits=DocumentLimits(max_bytes=100)), make_pdf([("text", 0)])
    )
    assert response.status_code == 413
    assert response.json()["code"] == "FILE_TOO_LARGE"


def test_encrypted_pdf_with_empty_user_password_is_rejected():
    document = pymupdf.open()
    document.new_page().insert_text((50, 80), "example")
    pdf = document.tobytes(
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        owner_pw="owner",
        user_pw="",
    )
    document.close()
    response = upload(client(), pdf)
    assert response.status_code == 422
    assert response.json()["code"] == "ENCRYPTED_PDF"


def test_truncated_or_duplicate_multipart_is_rejected():
    http = client()
    truncated = http.post(
        "/api/v1/documents/analyze",
        content=b'--x\r\nContent-Disposition: form-data; name="file"; filename="a.pdf"\r\n'
        b"Content-Type: application/pdf\r\n\r\n%PDF-1.7",
        headers={"content-type": "multipart/form-data; boundary=x"},
    )
    assert truncated.status_code == 400
    duplicate = http.post(
        "/api/v1/documents/analyze",
        files=[
            ("file", ("one.pdf", b"%PDF-1.7", "application/pdf")),
            ("file", ("two.pdf", b"%PDF-1.7", "application/pdf")),
        ],
    )
    assert duplicate.status_code == 400


def test_multipart_parser_does_not_log_malformed_content(caplog):
    response = client().post(
        "/api/v1/documents/analyze",
        content=b"--x\r\nBad Header: secret\r\n\r\nprivate content",
        headers={"content-type": "multipart/form-data; boundary=x"},
    )
    assert response.status_code == 400
    assert "private content" not in response.text
    assert not any(
        record.name in ("python_multipart.multipart", "swisspii.multipart")
        for record in caplog.records
    )


def test_streamed_oversize_upload_is_rejected_without_content_length():
    chunks = iter(
        [
            b'--x\r\nContent-Disposition: form-data; name="file"; filename="a.pdf"\r\n'
            b"Content-Type: application/pdf\r\n\r\n",
            b"%PDF-" + b"x" * 150,
            b"\r\n--x--\r\n",
        ]
    )
    response = client(limits=DocumentLimits(max_bytes=100)).post(
        "/api/v1/documents/analyze",
        content=chunks,
        headers={"content-type": "multipart/form-data; boundary=x"},
    )
    assert response.status_code == 413
    assert response.json()["code"] == "FILE_TOO_LARGE"


def test_ocr_missing_language_is_explicit():
    def run(*args, **kwargs):
        return subprocess.CompletedProcess(
            args, 0, stdout=b"List of languages:\neng\n", stderr=b""
        )

    document = pymupdf.open(stream=make_pdf([("image", 0)]), filetype="pdf")
    with pytest.raises(PageError, match="OCR_LANGUAGES_UNAVAILABLE"):
        TesseractOCR(DocumentLimits(), run=run).extract(document[0])
    document.close()


def test_ocr_and_text_limits_do_not_silently_truncate():
    image = upload(
        client(limits=DocumentLimits(max_pixels=1)), make_pdf([("image", 0)])
    )
    assert image.status_code == 503
    assert image.json()["warnings"] == [{"page": 1, "code": "PAGE_RENDER_LIMIT"}]
    text = upload(
        client(limits=DocumentLimits(max_page_characters=10)), make_pdf([("text", 0)])
    )
    assert text.status_code == 503
    assert text.json()["warnings"] == [{"page": 1, "code": "PAGE_TEXT_LIMIT"}]


def test_ocr_timeout_does_not_expose_subprocess_output():
    def run(*args, **kwargs):
        raise subprocess.TimeoutExpired(args, 1, output=b"private text")

    document = pymupdf.open(stream=make_pdf([("image", 0)]), filetype="pdf")
    with pytest.raises(PageError, match="OCR_TIMEOUT") as error:
        TesseractOCR(DocumentLimits(), run=run).extract(document[0])
    assert "private text" not in str(error.value)
    document.close()


def test_openapi_documents_multipart_and_errors():
    schema = client().get("/openapi.json").json()
    operation = schema["paths"]["/api/v1/documents/analyze"]["post"]
    assert "multipart/form-data" in operation["requestBody"]["content"]
    assert {"200", "400", "413", "415", "422", "503"} <= set(operation["responses"])
    assert "example" in operation["responses"]["200"]["content"]["application/json"]
    assert "example" in operation["responses"]["422"]["content"]["application/json"]
    assert client().get("/docs").status_code == 404
