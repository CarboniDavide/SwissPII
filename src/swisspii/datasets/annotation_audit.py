import re

from swisspii.datasets.generator import DatasetSample


class AnnotationConsistencyAuditor:
    """Identify potential annotation inconsistencies."""

    EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

    def analyze(self, samples: list[DatasetSample]) -> dict:
        issues = []

        for sample in samples:
            for entity in sample.entities:
                value = sample.text[entity.start : entity.end]

                if entity.label == "PERSON" and "@" in value:
                    issues.append(
                        {
                            "sample_id": sample.id,
                            "issue": "PERSON_CONTAINS_EMAIL",
                        }
                    )

                if entity.label == "EMAIL":
                    if not self.EMAIL_PATTERN.fullmatch(value):
                        issues.append(
                            {
                                "sample_id": sample.id,
                                "issue": "INVALID_EMAIL_SPAN",
                            }
                        )

            for match in self.EMAIL_PATTERN.finditer(sample.text):
                covered = any(
                    entity.label == "EMAIL"
                    and entity.start == match.start()
                    and entity.end == match.end()
                    for entity in sample.entities
                )

                if not covered:
                    issues.append(
                        {
                            "sample_id": sample.id,
                            "issue": "UNANNOTATED_EMAIL",
                        }
                    )

        counts = {}

        for issue in issues:
            name = issue["issue"]
            counts[name] = counts.get(name, 0) + 1

        return {
            "samples": len(samples),
            "issues": issues,
            "counts": counts,
        }
