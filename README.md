# SwissPII

SwissPII is an experimental, local-first Python project for detecting potentially
personally identifiable information in French, German and Italian Swiss contexts.

It combines rule-based detection with an optional XLM-RoBERTa token-classification
model. The project is intended for research, controlled evaluation and software
engineering experimentation.

**Status:** Experimental / Not production-ready

## Supported detection

SwissPII provides an extensible detector interface and supports the following entity
categories:

- Person names
- Cities
- Postal addresses and street names
- Swiss cantons
- Email addresses
- Phone numbers
- Swiss dates
- Swiss social security identifiers (AHV/AVS)
- Swiss enterprise identifiers (UID)
- Swiss and international IBAN values
- Organizations

Regex detectors provide format and checksum-based validation. Neural detection uses
BIO-tagged character spans. Validation does not establish that an identifier is
assigned to a real person.

## Releases

| Release | Scope | Status |
|---|---|---|
| v0.1 | PERSON, CITY, EMAIL, AHV_AVS | Research baseline |
| v0.2 | Expanded Swiss PII categories | Experimental |

The v0.2 release is documented in
[the v0.2 model card](docs/model_card_v0.2.md). Real-world performance has not been
established.

## Installation

```powershell
python -m pip install -e .
```

For neural detection and model tooling:

```powershell
python -m pip install -e ".[ml]"
```

For Hugging Face publishing tooling:

```powershell
python -m pip install -e ".[huggingface]"
```

## Basic usage

```python
from swisspii.detectors.regex_detector import RegexDetector

detector = RegexDetector()
entities = detector.detect(
    "Contacter Marie Dupont au marie.dupont@example.invalid "
    "ou au +41 79 123 45 67."
)

for entity in entities:
    print(entity.type, entity.value, entity.start, entity.end, entity.is_valid)
```

Use synthetic or authorized test data. The repository does not include real personal
information.

## Neural evaluation

Training and evaluation scripts are provided for reproducible synthetic experiments:

```powershell
docker build -f Dockerfile.ml -t swisspii-ml:dev .
docker run --rm swisspii-ml:dev sh -c "ruff check . && ruff format --check . && pytest -q"
```

Evaluation outputs distinguish exact-span metrics, BIO/NER metrics and invalid BIO
transitions. Synthetic performance must not be interpreted as real-world accuracy.

## Publishing

The `models/swisspii-baseline-v0.2` package can be verified and uploaded to Hugging
Face with:

```powershell
python scripts/verify_hf_package.py
python scripts/publish_model.py --repo Niniteddu/swisspii-baseline-v0.2
```

Set `HF_TOKEN` through your local Hugging Face authentication workflow before
publishing.

## Limitations

- The model is trained primarily on synthetic, repetitive examples.
- Independent challenge coverage is small.
- Contextual PII policy and entity recognition are distinct concepts.
- False positives, false negatives and invalid BIO sequences remain possible.
- Valid checksums do not prove that an identifier is assigned or belongs to a real person.
- The project does not provide regulatory compliance, legal advice or guaranteed
  anonymization.

## Documentation

- [Annotation policy](docs/annotation_policy.md)
- [Baseline v0.1 model card](docs/model_card.md)
- [Baseline v0.2 model card](docs/model_card_v0.2.md)
- [MIT license](LICENSE)

## Attribution

The source project and fine-tuned weights are licensed under the MIT License.
SwissPII is based on `FacebookAI/xlm-roberta-base`, subject to the upstream model
license and terms.

Copyright (c) 2026 Davide Carboni.