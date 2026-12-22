# GitHub Copilot instructions for SwissPII

## Project mission and release status

SwissPII is an experimental, multilingual Python project for detecting potentially personally identifiable information in Swiss contexts (French, German, Italian and English). It combines rule-based detection with an optional XLM-RoBERTa token-classification model. The current neural checkpoint is **SwissPII Baseline v0.3 Experimental**, not production-ready. Do not claim regulatory compliance, safe anonymization, or real-world accuracy.

The repository is maintained by Davide Carboni. Prefer small, reviewable, object-oriented changes with tests and explicit assumptions. **Inspect the actual repository before editing**; this document is a guide based on the known architecture, not a substitute for reading the current code.

## Architecture and responsibilities

- `src/swisspii/core/entities.py`: immutable `PIIEntity(type, value, start, end, confidence=None, is_valid=None)`.
- `src/swisspii/core/engine.py`: `PIIEngine` accepts an iterable of `BaseDetector`, invokes each detector, concatenates results and sorts by `(start, end)`. It currently does **not** deduplicate or resolve overlapping detections. Preserve existing behavior unless explicitly asked to change it.
- `src/swisspii/detectors/base.py`: abstract `BaseDetector.detect(text) -> list[PIIEntity]` contract.
- `src/swisspii/detectors/`: regex detection and `neural_adapter.py`. `NeuralDetectorAdapter` bridges neural `EntitySpan` results into `PIIEntity` values using original text offsets. Keep neural dependencies optional for regex-only use.
- `src/swisspii/validators/`: Swiss-specific format/checksum validation; do not equate a valid checksum with a real or safely unassigned identifier.
- `src/swisspii/datasets/`: synthetic generation, template registries, value provider, splitting, validation, quality/diversity reporting, BIO encoding/audit, and Transformer token alignment.
- `src/swisspii/benchmarks/`: held-out diagnostic examples and an exact-text independence checker. Exact-text independence does not imply semantic or template independence.
- `src/swisspii/ml/`: Transformer encoder integration, PyTorch dataset, dynamic-padding collator, trainer, token/BIO metrics, `EntitySpan`/`SpanMetrics`, `SpanDecoder`, and optional `NeuralNERDetector`.
- `tests/`: unit and regression tests. `scripts/`: audits, evaluation, training and integration smoke tests. `docs/annotation_policy.md` is the source of truth for annotation conventions; `docs/model_card_v0.3.md` documents the current model release. `docs/model_card.md` and `docs/model_card_v0.2.md` are archived v0.1/v0.2 documentation.

## Data and model contracts

- `DatasetSample` has `id`, `language`, `text`, and `entities`; `DatasetEntity` contains `label`, `start`, `end`. Confirm exact definitions in `datasets/generator.py` before changing APIs.
- Offsets are zero-based character offsets with an **exclusive** end. The original substring must equal `text[start:end]`; never silently shift spans or normalize text before applying offsets.
- Supported v0.3 NER categories: `PERSON`, `CITY`, `EMAIL`, `AHV_AVS`, `ADDRESS`, `STREET`, `POSTAL_CODE`, `CANTON`, `PHONE`, `UID`, `IBAN`, `ORGANIZATION`, and `DATE`; BIO labels use `B-`, `I-`, and `O`. Transformer special tokens and padding labels use `-100`.
- Respect `docs/annotation_policy.md`: a `CITY` is annotated when relevant to identifiable personal information, not merely because a place name appears; an entire email is one `EMAIL` span, never separate `PERSON` pieces.
- Fast tokenizer offset mappings must be checked. Reject invalid or crossing spans, unaccounted truncation, and inconsistent sequence lengths; do not silently drop examples or invalid BIO predictions.
- `SpanDecoder` is strict about invalid `I-` transitions. Report invalid BIO sequences separately from entity-level false positives and false negatives.
- Regex validation, neural inference, and semantic/contextual PII policy are distinct concepts. Do not fabricate confidence scores or validation flags; use `None` when unknown.

## Known baseline and evaluation limits

- Synthetic v6: 2,344 train, 784 validation, 784 test samples. The v0.3 checkpoint was fine-tuned from `FacebookAI/xlm-roberta-base` for one epoch, seed 42, batch size 4, AdamW, learning rate `2e-5`.
- Reported v0.3 train loss `0.2693`, validation loss `0.0051`. Synthetic test exact-span F1 was `1.0000` in each language, with no invalid BIO sequences; the 12-example diagnostic challenge was not representative and is documented in `docs/model_card_v0.3.md`.
- Historical v0.1/v0.2 cards and metrics remain for provenance only. Their Hugging Face checkpoints were removed and must not be presented as available releases.
- A tokenizer regex warning appeared when reloading the saved local tokenizer under Transformers 4.57.x; investigate compatibility before changing tokenizer settings or comparing model versions.
- Last user-reported full regression run: **142 passed, 12 subtests passed** at neural-adapter integration. Subsequent smoke tests succeeded; always run current tests instead of assuming this count remains current.

## Coding practices

1. Favor composition, dependency injection, small cohesive classes and stable public interfaces. Do not rewrite working components just to add a feature.
2. Keep the `PIIEngine` independent of `torch` and `transformers`. Heavy ML dependencies belong in the optional ML path.
3. Use type hints, docstrings where useful, deterministic seeds, explicit validation and descriptive errors. Prefer immutable data objects for spans and entities.
4. Do not invent labels, detector capabilities, file paths, metrics or benchmark counts. Inspect existing enums, constructors and tests first.
5. Preserve split isolation and avoid template/data leakage. Never tune directly against the final challenge benchmark without recording the resulting evaluation contamination.
6. Add focused regression tests for changes, especially span boundaries, negative examples, overlapping entities, invalid BIO, batch padding, and error propagation.
7. Ruff enforces `B905`: use `zip(..., strict=True)` when sequence lengths must match. Run `ruff format`, `ruff check`, and `pytest` before proposing a commit.
8. Avoid introducing real personal data, credentials, production identifiers or potentially assigned Swiss AVS numbers into examples, tests, logs or public artifacts.

## Development and verification

Primary development environment: Windows PowerShell with Docker/WSL2; Python 3.11 in the project containers. `Dockerfile.ml` builds the reusable CPU ML image `swisspii-ml:dev`.

```powershell
docker build -f Dockerfile.ml -t swisspii-ml:dev .
docker run --rm swisspii-ml:dev sh -c "ruff check . && ruff format --check . && pytest -q"
```

For local changes not yet baked into the image, rebuild first. Neural inference/training may require a read-only bind mount of `models/` and adequate CPU/RAM. Test both unit-level contracts and end-to-end smoke tests when touching integrations. Record actual command outputs rather than asserting success in advance.

## Release, licensing and security

- The project and fine-tuned weights are intended to use **MIT**; retain the root `LICENSE` and copyright notice (Davide Carboni, 2026), plus upstream XLM-RoBERTa attribution and terms.
- `/models` is intentionally in `.gitignore` for GitHub. Never force-add model weights, checkpoints, caches, `.env` files or access tokens to Git.
- GitHub source repository: `https://github.com/CarboniDavide/SwissPII`.
- v0.1 and v0.2 Hugging Face repositories have been removed. Do not restore or link those model repository names.
- The current public Hugging Face target, when published, is `carbonidavide/swisspii-baseline-v0.3`; its model card and license must remain consistent with the repository documentation.
- Before a public release, check licenses, model card, dependency versions, exact base-model revision, privacy/security of artifacts, and reproducibility. Clearly label the release **Experimental / Not production-ready**.
- The MIT warranty disclaimer is not a promise of absolute immunity from applicable legal obligations. Never present SwissPII as a sole anonymization or compliance mechanism.

## When asked to make changes

Read the affected files and their tests; state the smallest intended change; implement it; run focused tests and then the full suite; report results and remaining limitations. For new ML evaluations, keep exact-span metrics, invalid BIO counts, per-language/category results, and benchmark provenance distinct. If repository details differ from this document, trust the checked-in code and update these instructions accordingly.
