# Experimental PDF document API

The optional document service analyzes text-based, scanned and mixed PDFs locally.
It does not redact or anonymize documents. The default engine uses `RegexDetector`
only: it does not detect every SwissPII label and does not load a neural model.
Results are experimental and may contain false positives or miss personal data.

## Licensing

The `documents` extra includes PyMuPDF, which is available under AGPLv3 or a
commercial license. The separate licensing terms and obligations of PyMuPDF, MuPDF,
Tesseract and the installed language data must be reviewed before deployment or
distribution. The MIT license of SwissPII's own source does not replace those terms.
See [PyMuPDF licensing](https://pymupdf.io/licensing) and
[Tesseract documentation](https://tesseract-ocr.github.io/tessdoc/Installation.html).

## Run locally with Docker

The image installs Tesseract and its French, German, Italian and English language
packs. OCR is optional for PDFs with usable native text; the Python package's base
installation does not require the document dependencies or Tesseract.

```powershell
docker build -f Dockerfile.documents -t swisspii-documents:dev .
docker run --rm -p 127.0.0.1:8000:8000 swisspii-documents:dev
```

### Choose the detectors

If you do not already have a `.env` file, copy the example and edit it:

```powershell
Copy-Item .env.example .env
```

Set `SWISSPII_DETECTION_MODE` to one of:

- `regex`: use only regex detection; no neural dependencies or checkpoint are needed.
- `neural`: use only the neural model.
- `both`: use both detectors; results can overlap or duplicate one another.

For `neural` or `both`, also set `SWISSPII_NEURAL_MODEL_PATH=/model` in `.env`
and mount the local checkpoint as shown below. The mode is selected at service
startup, not per request; restart the container after changing `.env`. Docker
reads the file only when passed `--env-file .env`; the Python API does not load
`.env` automatically. The file is local and excluded from Git and the build context.

For regex-only detection with the standard image:

```powershell
docker run --rm --env-file .env -p 127.0.0.1:8000:8000 swisspii-documents:dev
```

### Enable neural detection

The standard document image does not include PyTorch or Transformers. To build a
CPU image with both document and neural dependencies, first build the project's ML
image, then use it as the document image's base:

```powershell
docker build -f Dockerfile.ml -t swisspii-ml:dev .
docker build -f Dockerfile.documents --build-arg BASE_IMAGE=swisspii-ml:dev -t swisspii-documents-ml:dev .
docker run --rm --env-file .env -p 127.0.0.1:8000:8000 -v "${PWD}\models\swisspii-baseline-v0.3:/model:ro" swisspii-documents-ml:dev
```

`SWISSPII_NEURAL_MODEL_PATH` must point to an existing local checkpoint directory
inside the container. When the mode is `neural` or `both`, a missing or empty
path, missing dependencies or an invalid checkpoint prevents startup; the API does
not fall back silently or download model weights. In `regex` mode, the model path
is ignored, so it can remain configured when switching modes. Invalid modes also
prevent startup.

For backward compatibility, if `SWISSPII_DETECTION_MODE` is not set, the API uses
both detectors when `SWISSPII_NEURAL_MODEL_PATH` is set and regex alone otherwise.
Checkpoints and other local artifacts are excluded from the Docker build context
and mounted separately.

The service has no built-in authentication or TLS. Do not expose it to untrusted
networks without appropriate isolation, authentication, rate limiting, transport
security and request-size limits at the reverse proxy.

To install the Python dependencies separately, use `pip install -e ".[documents]"`
and install the Tesseract executable and the `fra`, `deu`, `ita` and `eng` language
packs. The OpenAPI specification is available at `/openapi.json`. Browser-based API
documentation is disabled to avoid loading third-party scripts from a CDN.

## Request

`POST /api/v1/documents/analyze` accepts exactly one multipart field named `file`.
Use an `application/pdf` or `application/octet-stream` file part containing a PDF.
For example:

```powershell
curl.exe -X POST -F "file=@sample.pdf;type=application/pdf" http://127.0.0.1:8000/api/v1/documents/analyze
```

The request body and file are read with bounded in-memory streaming; the application
does not intentionally write uploads or OCR images to temporary files. Configure
the operating system, reverse proxy, server logs, swap and crash dumps appropriately
for sensitive data. Disable request-body logging and tracing in surrounding systems.
The response contains entity locations and may itself be sensitive.

## Response and coordinate contract

The response contains `status`, the page count, `page_details`, `entities` and
`warnings`. It does not include extracted text or entity values.

- Offsets are **per page**, zero-based Unicode code-point offsets into the canonical
  extracted page text, with an exclusive `end`. Pages are analyzed separately;
  entities spanning page boundaries are not detected.
- Canonicalization removes leading/trailing whitespace, collapses consecutive
  whitespace, and uses `\n` between lines. Unicode characters are otherwise
  preserved. Native extraction order is determined by PyMuPDF; OCR order is
  determined by Tesseract.
- Each `boxes` entry is `[x0, y0, x1, y1]` in PDF points, relative to the top-left
  of the **unrotated CropBox**; x grows rightward and y downward. `width`, `height`
  and the original page `rotation` are provided in `page_details`.
- Native text boxes are character-level. OCR boxes are word-level approximations:
  a substring of a word maps to the whole recognized word. An entity that cannot be
  mapped reliably has `mapped: false` and an empty `boxes` array.
- `source` is `text` or `ocr` when extraction succeeded. OCR is selected for pages
  with no usable native text and for large scanned images with only a short native
  text layer. This heuristic may not identify every mixed-content page.

`completed` means every page produced text and was analyzed. `partial` means at
least one page was incomplete or no text was extracted from a blank page; inspect
the page warnings. `failed` means no page could be analyzed due to processing
errors. An empty OCR result is marked incomplete rather than proof that the page
contains no personal data.

| HTTP status | Meaning |
|---|---|
| 200 | Completed or partial analysis; inspect `status` and `warnings`. |
| 400 | Malformed, incomplete or unsupported multipart structure. |
| 413 | File, request or page-count limit exceeded. |
| 415 | Unsupported request or file media type. |
| 422 | Invalid, corrupted, repaired or encrypted PDF. |
| 503 | No page could be analyzed due to a processing error. |

Error responses contain a stable `code` and a sanitized `message`. Page warnings
include `OCR_UNAVAILABLE`, `OCR_LANGUAGES_UNAVAILABLE`, `OCR_FAILED`, `OCR_TIMEOUT`,
`OCR_INVALID_OUTPUT`, `PAGE_RENDER_LIMIT`, `PAGE_TEXT_LIMIT`, `NO_TEXT_EXTRACTED`,
`DETECTION_FAILED`, `INVALID_DETECTOR_SPAN` and `PAGE_PROCESSING_FAILED`. OCR or
detector failures are never treated as successful empty detections.

## Limits

Defaults are 20 MiB per file, 100 pages, 20 million rendered pixels per page, 100,000
extracted characters per page, 200 DPI and 30 seconds per Tesseract invocation. Set
different values by passing a `DocumentLimits` instance to `create_app`. The PDF
parser is serialized within a process. These bounds do not replace process-level CPU,
memory, request-concurrency and execution-time limits for untrusted PDFs.

## Reusing an existing engine

Use the application factory to provide an already configured `PIIEngine`:

```python
from swisspii.api.app import create_app
from swisspii.core.engine import PIIEngine
from swisspii.detectors.regex_detector import RegexDetector

app = create_app(engine=PIIEngine([RegexDetector()]))
```

An injected engine takes precedence over the environment variables. Model context
limits can cause a page to fail with `DETECTION_FAILED`; text is not silently truncated.
There was no pre-existing HTTP text endpoint in this repository; no such endpoint
is modified by this service.
