FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

COPY pyproject.toml README.md ./
COPY src/ ./src/

RUN pip install --no-cache-dir -e ".[dev,huggingface]" \
    && pip install --no-cache-dir \
       torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir \
       "transformers>=4.45,<5" \
       "seqeval"

COPY tests/ ./tests/
COPY scripts/ ./scripts/

CMD ["pytest", "-q"]