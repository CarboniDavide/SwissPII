---
language:
- fr
- de
- it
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

# SwissPII Baseline v0.1 Experimental

> **Archived release.** This historical model card describes an experimental
> checkpoint that was removed from Hugging Face. The v0.1 weights are no longer
> available from the SwissPII Hugging Face repository and this release is not
> supported as a current training or inference target.

**SwissPII** is an experimental multilingual named entity recognition (NER) model developed by Davide Carboni to explore the detection of personally identifiable information (PII) in Swiss-language contexts.

It is fine-tuned from XLM-RoBERTa Base and currently supports French, German and Italian.

**Status: Research prototype. Not production-ready.**

## Model details

| Property | Value |
|---|---|
| Architecture | XLM-RoBERTa Base |
| Task | Token classification / NER |
| Languages | French, German, Italian |
| Training | Supervised fine-tuning |
| Training data | Synthetic SwissPII v4 |
| Training seed | 42 |
| Epochs | 1 |
| Batch size | 4 |
| Learning rate | 2e-5 |
| Optimizer | AdamW |

## Entity categories

The v0.1 baseline predicts four entity categories:

- **PERSON:** Names of individuals.
- **CITY:** Geographic locations annotated according to the project's PII policy.
- **EMAIL:** Complete email addresses.
- **AHV_AVS:** Swiss social security number patterns.

The project label catalogue also reserves expanded categories for later releases:
ADDRESS, STREET, POSTAL_CODE, CANTON, PHONE, UID, IBAN, ORGANIZATION and DATE.
Expanded regex labels can already be detected by the public Python interface, while ORGANIZATION
and contextual address types require further neural-data coverage before claiming reliable model
generalization.

Annotations use the BIO tagging scheme, with separate beginning and continuation labels.

## Training data

The model was fine-tuned using a programmatically generated multilingual dataset.

| Split | Samples |
|---|---:|
| Training | 723 |
| Validation | 240 |
| Test | 240 |
| Total | 1,203 |

The data includes synthetic names, locations, email addresses, formatted Swiss social security identifiers and a small number of negative examples.

The dataset uses a limited number of linguistic templates. Although identities are separated between splits, the splits share similar sentence structures.

Synthetic AHV/AVS values may have valid checksums and are not guaranteed to be unassigned identifiers. The training dataset is not included in this model release.

## Evaluation

### Synthetic v4 evaluation

The initial synthetic test set produced an entity-level F1 of 1.0000 for PERSON, CITY, EMAIL and AHV_AVS under the project's BIO-based evaluation procedure.

These results should not be interpreted as real-world accuracy because the evaluation data closely resembles the training data.

### Generalization challenge

A small challenge set of nine examples, three per language, produced the following exact-span results:

| Language | Precision | Recall | F1 |
|---|---:|---:|---:|
| French | 0.6667 | 0.6667 | 0.6667 |
| German | 0.6667 | 0.6667 | 0.6667 |
| Italian | 0.6667 | 0.6667 | 0.6667 |

The evaluation also recorded one invalid BIO sequence per language.

Observed failures included:

- Geographic names recognized as PII in contexts where the annotation policy treated them as ordinary mentions.
- Email subwords incorrectly classified as parts of person names.
- Invalid BIO transitions affecting complete-span reconstruction.

This challenge set is diagnostic, not statistically representative. It does not establish generalization performance across real Swiss documents.

### Training losses

- Mean training loss: **0.2873**
- Validation loss: **0.0029**

These losses are not accuracy percentages.

## Intended uses

SwissPII is intended for:

- Research and educational experiments in multilingual PII detection.
- Demonstrations of synthetic-data generation and Transformer fine-tuning.
- Testing NER architectures and evaluation procedures.
- Further development of privacy-aware software.

## Limitations and risks

SwissPII v0.1 has several important limitations:

1. Training relies on repetitive synthetic templates.
2. The independent challenge set is very small.
3. Contextual distinctions are not consistently learned.
4. Email recognition can produce invalid BIO sequences.
5. Real-world document performance has not been established.
6. The model has not undergone comprehensive privacy, fairness, security or robustness evaluation.
7. The model may produce false positives, false negatives and incomplete entity boundaries.

**Do not rely on this model as the sole mechanism for anonymization, regulatory compliance, access control or protection of sensitive personal information.**

Any use involving real personal data requires appropriate privacy safeguards and independent validation.

## Reproducibility

The project includes a Python implementation, synthetic dataset generation, automated tests, Docker-based execution and evaluation scripts.

Source repository: https://github.com/CarboniDavide/SwissPII

The published checkpoint is an experimental baseline. Reproducibility also depends on the exact software versions, model revision and execution environment, which should be recorded in the release documentation.

## Base model and attribution

SwissPII is derived from FacebookAI/xlm-roberta-base, a multilingual pretrained Transformer released under the MIT License.

The upstream model and its original authors retain their respective attribution and license terms.

SwissPII source code and fine-tuned model weights are released under the MIT License.

Copyright (c) 2026 Davide Carboni.

The software and model are provided "AS IS", without warranty of any kind. The MIT License includes a limitation of liability. See the LICENSE file for the complete terms.

## Author

**Davide Carboni**

Software Developer

Project: SwissPII

https://github.com/CarboniDavide/SwissPII

## Release status

**v0.1 Experimental**

This release is intended to document an initial working baseline and its limitations, not to claim production-level PII detection performance.