# SwissPII Baseline v0.2 Experimental

> **Archived release.** This historical model card describes an experimental
> checkpoint that was removed from Hugging Face. The v0.2 weights are no longer
> available from the SwissPII Hugging Face repository and this release is not
> supported as a current training or inference target.

This release extends the experimental v0.1 checkpoint with expanded Swiss PII labels:
ADDRESS, STREET, POSTAL_CODE, CANTON, PHONE, UID, IBAN, ORGANIZATION and DATE.

## Training

- Base model: `FacebookAI/xlm-roberta-base`
- Dataset: Synthetic SwissPII v5
- Languages: French, German, Italian
- Training seed: 42
- Epochs: 1
- Batch size: 4
- Optimizer: AdamW
- Learning rate: 2e-5
- Train loss: 0.4128
- Validation loss: 0.0097

## Synthetic evaluation

Precision, recall and F1 were 1.0000 overall and for ADDRESS, CANTON, CITY, DATE,
IBAN, ORGANIZATION, PERSON, PHONE, POSTAL_CODE, STREET and UID.
No real-person accuracy or safety claim follows from this result.

## Independent challenge v3

| Language | Precision | Recall | F1 | Invalid BIO |
|---|---:|---:|---:|---:|
| French | 0.5000 | 0.1667 | 0.2500 | 1 |
| German | 1.0000 | 0.5000 | 0.6667 | 1 |
| Italian | 0.5000 | 1.0000 | 0.6667 | 0 |

The challenge set is small and diagnostic. It demonstrates that expanded-category
generalization is incomplete, particularly for French address and UID/IBAN spans.

## Limitations

- Synthetic and repetitive templates dominate training.
- Real-world document performance is unknown.
- The challenge set is not statistically representative.
- Regex validation is distinct from identifier assignment or real-person status.
- BIO predictions can contain invalid transitions or incomplete spans.
- Do not use the model as a sole anonymization, compliance or access-control mechanism.
