# SwissPII

SwissPII is an experimental, local-first Python project for detecting potentially
personally identifiable information in Swiss contexts, including French, German,
Italian and English.

It combines rule-based detection with an optional XLM-RoBERTa token-classification
model. The project is intended for research, controlled evaluation and software
engineering experimentation.

**Status:** Experimental / Not production-ready

## Supported detection

The neural label catalogue includes the following entity categories. The v0.3
training dataset covers all of them in each of the four languages; coverage does not
establish real-world accuracy.

- Person names
- Cities
- Postal addresses and street names
- Swiss cantons
- Email addresses
- Phone numbers
- Swiss dates
- Swiss social security identifiers (AHV/AVS)
- Swiss enterprise identifiers (UID)
- IBAN values
- Organizations

The regex detector covers a subset of these categories, including Swiss IBAN formats.
Neural detection uses BIO-tagged character spans. Format and checksum validation
does not establish that an identifier is assigned to a real person.

## Releases

| Release | Scope | Status |
|---|---|---|
| v0.1 | PERSON, CITY, EMAIL, AHV_AVS | Research baseline |
| v0.2 | Expanded Swiss PII categories | Experimental |
| v0.3 | Four-language experimental baseline | Training and evaluation described in the model card |

See the model cards for release-specific training and evaluation. Real-world
performance has not been established.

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
entities = detector.detect("Contact: synthetic.person@example.invalid")

for entity in entities:
    print(entity.type, entity.value, entity.start, entity.end, entity.is_valid)
```

Use synthetic or authorized test data. The repository does not include real personal
information.

## PDF document API

An optional experimental HTTP service analyzes text-based and scanned PDFs using
local Tesseract OCR. It does not redact PDFs or guarantee complete PII detection.
The default service uses regex detection only.

See the [document API guide](docs/document_api.md) for Docker setup, request and
response contracts, privacy limits and dependency licensing. In particular,
PyMuPDF is available under AGPLv3 or a commercial license and has terms separate
from SwissPII's MIT license.

## Neural evaluation

To run the tests using the project container:

```powershell
docker build -f Dockerfile.ml -t swisspii-ml:dev .
docker run --rm swisspii-ml:dev sh -c "ruff check . && ruff format --check . && pytest -q"
```

To train a new v0.3 checkpoint from XLM-RoBERTa base and evaluate it, mount the
workspace into the container:

```powershell
docker run --rm -e PYTHONPATH=/workspace/src -v "${PWD}:/workspace" -w /workspace swisspii-ml:dev python scripts/train_v03.py
docker run --rm -e PYTHONPATH=/workspace/src -v "${PWD}:/workspace" -w /workspace swisspii-ml:dev python scripts/evaluate_v03.py
```

Training requires access to the base model and refuses to overwrite a non-empty
output directory. Evaluation reports exact-span metrics on valid BIO sequences and
counts excluded invalid sequences separately. Synthetic performance must not be
interpreted as real-world accuracy.

## Publishing

After training and evaluation, a local v0.3 package can be checked and uploaded to a
separate Hugging Face model repository:

```powershell
python scripts/verify_hf_package.py --model-dir models/swisspii-baseline-v0.3
python scripts/publish_model.py --model-dir models/swisspii-baseline-v0.3 --repo Niniteddu/swisspii-baseline-v0.3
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
- [Baseline v0.3 model card](docs/model_card_v0.3.md)
- [MIT license](LICENSE)

## Attribution

The source project and fine-tuned weights are licensed under the MIT License.
SwissPII is based on `FacebookAI/xlm-roberta-base`, subject to the upstream model
license and terms.

Copyright (c) 2026 Davide Carboni.