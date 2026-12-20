from collections import Counter

from swisspii.datasets.bio_encoder import BIOEncoder
from swisspii.datasets.generator import DatasetSample


class BIOAudit:
    """Audit BIO conversion across dataset splits."""

    def __init__(self):
        self.encoder = BIOEncoder()

    def analyze(
        self,
        datasets: dict[str, list[DatasetSample]],
    ) -> dict:
        report = {"splits": {}, "total": {}}

        total_samples = 0
        total_success = 0
        total_failed = 0

        for split, samples in datasets.items():
            successful = 0
            failures = []
            tags = Counter()

            for sample in samples:
                try:
                    encoded = self.encoder.encode(sample)
                except (ValueError, TypeError) as error:
                    failures.append(
                        {
                            "id": sample.id,
                            "reason": str(error),
                        }
                    )
                    continue

                successful += 1
                tags.update(encoded.tags)

            failed = len(failures)

            report["splits"][split] = {
                "samples": len(samples),
                "successful": successful,
                "failed": failed,
                "bio_tags": dict(sorted(tags.items())),
                "failures": failures,
            }

            total_samples += len(samples)
            total_success += successful
            total_failed += failed

        report["total"] = {
            "samples": total_samples,
            "successful": total_success,
            "failed": total_failed,
        }

        return report
