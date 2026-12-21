---
language:
  - fr
  - de
  - it
  - en
library_name: transformers
pipeline_tag: token-classification
base_model: FacebookAI/xlm-roberta-base
license: mit
tags:
  - named-entity-recognition
  - pii-detection
  - swiss
  - multilingual
  - experimental
---

# SwissPII Baseline v0.3 Experimental

**Research prototype. Not production-ready.** This four-language baseline is
designed to identify potentially personal information in Swiss contexts in French,
German, Italian and English. It is fine-tuned from `FacebookAI/xlm-roberta-base`,
not from a previous SwissPII checkpoint.

## Source code and document API

The [SwissPII source code](https://github.com/CarboniDavide/SwissPII) includes an
optional experimental HTTP API for local PDF text extraction and OCR. The API uses
regex detection by default and does not load this neural model unless explicitly
configured. It does not redact or anonymize PDFs. See the
[document API guide](https://github.com/CarboniDavide/SwissPII/blob/main/docs/document_api.md)
for setup, limitations, privacy and dependency licensing.

## Entity categories

PERSON, CITY, EMAIL, AHV_AVS, ADDRESS, STREET, POSTAL_CODE, CANTON, PHONE, UID,
IBAN, ORGANIZATION and DATE. A label in the dataset is not a guarantee of
recognition or of personal-data status in every context.

## Data and training

Training uses the synthetic dataset produced by `SyntheticDatasetBuilder.build()`
(called `build_v6` in the original checkpoint's training metadata).
The splits are identity-disjoint and their exact texts do not overlap, but share
templates and other values. Therefore their results do not demonstrate generalization
to new templates or real documents. Synthetic identifiers can coincide with assigned
identifiers and must be handled with care.

The training script records the precise upstream revision, dependency versions,
split sizes, configuration and observed losses in `training_metadata.json` alongside
the checkpoint. The tokenizer uses the original `fix_mistral_regex=False` behavior;
changing it changes token offsets and requires a separate compatibility evaluation.

For the checkpoint produced in this experiment, the base revision was
`e73636d4f797dec63c3081bb6ed5c7b0bb3f2089`. The train/validation/test splits
contained 2,344/784/784 samples. One epoch used seed 42, batch size 4 and AdamW
at learning rate 2e-5; train loss was 0.2693 and validation loss was 0.0051.
The recorded environment used PyTorch 2.16.0+cpu and Transformers 4.57.6.

## Evaluation

The evaluation script writes exact-span results by language and category to
`evaluation.json`. Samples with invalid BIO transitions are counted separately and
excluded from span metrics; those metrics therefore apply only to valid sequences.
The diagnostic challenge combines previously used v0.2 cases with three new English
cases. It is small and not a clean, untouched final benchmark. Exact-text
independence from v6 splits is checked; this does not establish semantic or template
independence.

On the synthetic test split, exact-span F1 was 1.0000 in each language, with no
invalid BIO sequences. Because the splits share templates, this result is not
evidence of real-world accuracy.

The 12-example diagnostic challenge produced the following results. Each language
has three examples, of which one had an invalid BIO sequence and was excluded from
the span metrics:

| Language | Evaluated / total | Precision | Recall | F1 | Invalid BIO |
|---|---:|---:|---:|---:|---:|
| French | 2 / 3 | 0.6667 | 1.0000 | 0.8000 | 1 |
| German | 2 / 3 | 0.6667 | 1.0000 | 0.8000 | 1 |
| Italian | 2 / 3 | 0.6667 | 1.0000 | 0.8000 | 1 |
| English | 2 / 3 | 0.2500 | 0.5000 | 0.3333 | 1 |

These conditional scores omit one third of the examples in each language and must
not be treated as overall performance. In particular, the English diagnostic set
is too small to establish reliable English-language detection.

## Limitations

Training data is synthetic and repetitive. Evaluation does not establish accuracy on
real Swiss or English-language documents. False positives, false negatives, invalid BIO
sequences and incomplete spans are possible. Format and checksum validation does not
establish ownership or assignment. Do not rely on this model as the sole mechanism
for anonymization, regulatory compliance, access control or protection of sensitive
personal information.

SwissPII and the fine-tuned weights are intended to be distributed under the MIT
License. Retain the upstream XLM-RoBERTa attribution and terms.
