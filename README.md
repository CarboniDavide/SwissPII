<div align="center">

<img src="docs/assets/swisspii-intro.jpeg" alt="SwissPII experimental multilingual PII detection" width="800" />

# SwissPII

### Experimental, local-first PII detection for Swiss contexts

**_Detect potentially identifiable information across French, German, Italian and English._**

<p>
<img src="https://img.shields.io/badge/100%25-LOCAL-7c3aed?style=for-the-badge" alt="Local-first" />
<img src="https://img.shields.io/badge/GDPR-BY%20DESIGN-7c3aed?style=for-the-badge" alt="Privacy-focused design" />
<img src="https://img.shields.io/badge/EXPERIMENTAL-NOT%20PRODUCTION%20READY-7c3aed?style=for-the-badge" alt="Experimental, not production-ready" />
</p>

<p>
<img src="https://img.shields.io/badge/languages-French%20%7C%20German%20%7C%20Italian%20%7C%20English-blue" alt="Four languages" />
<img src="https://img.shields.io/badge/NER%20categories-13-blue" alt="13 neural categories" />
<img src="https://img.shields.io/badge/detection-regex%20%7C%20neural-blue" alt="Regex and neural detection" />
<img src="https://img.shields.io/badge/data-synthetic-brightgreen" alt="Synthetic research data" />
<img src="https://img.shields.io/badge/API%20key-none-brightgreen" alt="No API key required for local detection" />
</p>

**📄 [Read the v0.3 model card](docs/model_card_v0.3.md)** — data, training, evaluation and limitations

<sub>Python package · local regex detection · optional XLM-RoBERTa inference · synthetic benchmarks</sub>

</div>

SwissPII combines rule-based detection with an optional XLM-RoBERTa token-classification
model. It is intended for research, controlled evaluation and software engineering
experimentation. It is not a guarantee of anonymization or regulatory compliance.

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
| v0.1 | PERSON, CITY, EMAIL, AHV_AVS | Retired; removed from Hugging Face |
| v0.2 | Expanded Swiss PII categories | Retired; removed from Hugging Face |
| v0.3 | Four-language experimental baseline | Training and evaluation described in the model card |

The v0.1 and v0.2 cards remain available as historical documentation, but their
checkpoints are no longer published on Hugging Face and are not supported by the
repository. Only the v0.3 training and evaluation workflow is current. Real-world
performance for v0.3 has not been established.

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
The default service uses regex detection only. Configure regex, neural, or both
with a `.env` file and a local checkpoint as described in the document API guide.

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
docker run --rm -e PYTHONPATH=/workspace/src -v "${PWD}:/workspace" -w /workspace swisspii-ml:dev python scripts/train.py
docker run --rm -e PYTHONPATH=/workspace/src -v "${PWD}:/workspace" -w /workspace swisspii-ml:dev python scripts/evaluate.py
```

Training requires access to the base model and refuses to overwrite a non-empty
output directory. Evaluation reports exact-span metrics on valid BIO sequences and
counts excluded invalid sequences separately. Synthetic performance must not be
interpreted as real-world accuracy.

The training and evaluation scripts generate the dataset in memory; no JSONL
files in a local `datasets` directory are required. The v0.1 and v0.2 model cards
are retained as historical release documentation, not as supported training paths.

## Publishing

After training and evaluation, a local v0.3 package can be checked and uploaded to a
separate Hugging Face model repository:

```powershell
python scripts/verify_hf_package.py --model-dir models/swisspii-baseline-v0.3
python scripts/publish_model.py --model-dir models/swisspii-baseline-v0.3 --repo carbonidavide/swisspii-baseline-v0.3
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
- [Archived baseline v0.1 model card](docs/model_card.md)
- [Archived baseline v0.2 model card](docs/model_card_v0.2.md)
- [Baseline v0.3 model card](docs/model_card_v0.3.md)
- [MIT license](LICENSE)

## Attribution

The source project and fine-tuned weights are licensed under the MIT License.
SwissPII is based on `FacebookAI/xlm-roberta-base`, subject to the upstream model
license and terms.

Copyright (c) 2026 Davide Carboni.