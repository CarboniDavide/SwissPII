# SwissPII Annotation Policy v0.1

## 1. Purpose

SwissPII identifies potentially personal information in multilingual Swiss documents. Its initial scope covers French, German and Italian.

The annotation policy distinguishes entity recognition from contextual personal-data identification.

## 2. Entity labels

| Label | Definition |
|---|---|
| PERSON | A person's name used to identify or refer to an individual. |
| CITY | A locality associated with an identifiable person's personal information. |
| EMAIL | An email address that may identify or contact an individual. |
| AHV_AVS | A Swiss social security identifier associated with an individual. |
| ADDRESS | A complete street address associated with an identifiable person. |
| STREET | The street name and number component of a Swiss address. |
| POSTAL_CODE | A four-digit Swiss postal code. |
| CANTON | A Swiss canton name or official abbreviation in personal context. |
| PHONE | A Swiss or international telephone number used as a personal contact. |
| UID | A Swiss enterprise identifier; not treated as proof of a real unassigned entity. |
| IBAN | An international bank account number, including Swiss IBANs. |
| ORGANIZATION | An organization contextually associated with an identifiable person. |
| DATE | A date associated with an individual or personal record. |

## 3. Annotation rules

### PERSON
Annotate complete personal names when referring to individuals. Do not annotate names used only as linguistic examples.

### CITY
Annotate a locality when it contributes to information about an identifiable person, such as residence or personal administrative records.

Do not annotate a locality mentioned solely as a word, example or unrelated geographical reference.

### EMAIL
Annotate the complete email address, including the local part, `@` and domain, when it represents an individual contact or potentially identifying address.

Do not annotate partial components separately as PERSON.

### AHV_AVS
Annotate complete Swiss social security identifiers in relevant personal contexts. Use synthetic or controlled test data for development.

## 4. Span boundaries

- Use zero-based character offsets.
- The end offset is exclusive.
- Exclude surrounding whitespace and punctuation not belonging to the entity.
- Preserve the original text exactly.
- Do not create overlapping annotations in the initial dataset.

## 5. Negative examples

Include sentences without personal information, including mentions of cities, names and technical identifiers that do not represent personal data under this policy.

## 6. Quality assurance

- Validate all annotation offsets.
- Check consistency across French, German and Italian.
- Keep training and evaluation examples separate.
- Record ambiguous cases and their annotation decisions.
- Review difficult examples before adding them to the benchmark.

## 7. Limitations


This annotation policy is part of the SwissPII project, distributed under the MIT License. See the LICENSE file in the source repository for the applicable terms.

The policy is provided for research and engineering purposes only. It does not constitute legal advice or guarantee compliance with Swiss data protection legislation.

## v0.3 language extension

The v0.3 synthetic dataset additionally includes English. Existing entity boundaries,
contextual rules and non-overlap requirements apply to English examples as well. This
extension does not establish performance on real-world English documents.
