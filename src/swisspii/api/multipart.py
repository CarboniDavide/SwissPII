import logging

from python_multipart import MultipartParser
from python_multipart.exceptions import MultipartParseError
from python_multipart.multipart import parse_options_header
from starlette.requests import Request

from swisspii.documents.models import DocumentError


async def read_pdf_upload(request: Request, max_bytes: int) -> bytes:
    """Read one bounded multipart file into memory without temporary files."""
    content_type, options = parse_options_header(request.headers.get("content-type"))
    boundary = options.get(b"boundary")
    if content_type.lower() != b"multipart/form-data" or not boundary:
        raise DocumentError(
            "UNSUPPORTED_MEDIA_TYPE", "Expected multipart/form-data.", 415
        )
    if len(boundary) > 70 or b"\r" in boundary or b"\n" in boundary:
        raise DocumentError("INVALID_MULTIPART", "Invalid multipart boundary.", 400)

    max_body = max_bytes + 64 * 1024
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            length = int(content_length)
            if length < 0:
                raise ValueError
        except ValueError as exc:
            raise DocumentError(
                "INVALID_MULTIPART", "Invalid content length.", 400
            ) from exc
        if length > max_body:
            raise DocumentError("FILE_TOO_LARGE", "PDF exceeds the size limit.", 413)

    payload = bytearray()
    header_name = bytearray()
    header_value = bytearray()
    headers: dict[bytes, bytes] = {}
    part_count = 0
    ended = False

    def part_begin() -> None:
        nonlocal part_count
        part_count += 1
        if part_count != 1:
            raise DocumentError("INVALID_MULTIPART", "Expected one PDF file.", 400)
        headers.clear()

    def header_begin() -> None:
        header_name.clear()
        header_value.clear()

    def header_field(data: bytes, start: int, end: int) -> None:
        header_name.extend(data[start:end])

    def header_data(data: bytes, start: int, end: int) -> None:
        header_value.extend(data[start:end])

    def header_end() -> None:
        name = bytes(header_name).lower()
        if name in headers:
            raise DocumentError("INVALID_MULTIPART", "Duplicate multipart header.", 400)
        headers[name] = bytes(header_value)

    def headers_finished() -> None:
        disposition, params = parse_options_header(headers.get(b"content-disposition"))
        if (
            disposition.lower() != b"form-data"
            or params.get(b"name") != b"file"
            or not params.get(b"filename")
        ):
            raise DocumentError(
                "INVALID_MULTIPART", "Expected a file field named file.", 400
            )
        media_type, _ = parse_options_header(headers.get(b"content-type"))
        if media_type.lower() not in (b"application/pdf", b"application/octet-stream"):
            raise DocumentError("UNSUPPORTED_MEDIA_TYPE", "Expected a PDF file.", 415)

    def part_data(data: bytes, start: int, end: int) -> None:
        if len(payload) + end - start > max_bytes:
            raise DocumentError("FILE_TOO_LARGE", "PDF exceeds the size limit.", 413)
        payload.extend(data[start:end])

    def message_end() -> None:
        nonlocal ended
        ended = True

    parser = MultipartParser(
        boundary,
        callbacks={
            "on_part_begin": part_begin,
            "on_header_begin": header_begin,
            "on_header_field": header_field,
            "on_header_value": header_data,
            "on_header_end": header_end,
            "on_headers_finished": headers_finished,
            "on_part_data": part_data,
            "on_end": message_end,
        },
        max_header_count=8,
        max_header_size=4096,
    )
    # Parser diagnostics can include bytes from malformed requests.
    parser.logger = logging.Logger("swisspii.multipart")
    parser.logger.addHandler(logging.NullHandler())
    parser.logger.propagate = False
    received = 0
    try:
        async for chunk in request.stream():
            received += len(chunk)
            if received > max_body:
                raise DocumentError(
                    "FILE_TOO_LARGE", "Request exceeds the size limit.", 413
                )
            parser.write(chunk)
        parser.finalize()
    except MultipartParseError as exc:
        raise DocumentError(
            "INVALID_MULTIPART", "Malformed multipart request.", 400
        ) from exc
    if not ended or part_count != 1:
        raise DocumentError("INVALID_MULTIPART", "Incomplete multipart request.", 400)
    return bytes(payload)
