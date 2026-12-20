from dataclasses import dataclass


@dataclass(frozen=True)
class EntitySpan:
    label: str
    start: int
    end: int


class SpanMetrics:
    """Exact-match evaluation of predicted entity spans."""

    @staticmethod
    def evaluate(
        predictions: list[list[EntitySpan]],
        references: list[list[EntitySpan]],
    ) -> dict:
        if len(predictions) != len(references):
            raise ValueError("Different numbers of samples")

        tp = 0
        fp = 0
        fn = 0

        for predicted, expected in zip(predictions, references, strict=True):
            predicted_set = set(predicted)
            expected_set = set(expected)

            tp += len(predicted_set & expected_set)
            fp += len(predicted_set - expected_set)
            fn += len(expected_set - predicted_set)

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0

        f1 = (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )

        return {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    @staticmethod
    def evaluate_by_category(
        predictions: list[list[EntitySpan]],
        references: list[list[EntitySpan]],
        category: str,
    ) -> dict:
        if len(predictions) != len(references):
            raise ValueError("Different numbers of samples")

        filtered_predictions = [
            [span for span in spans if span.label == category] for spans in predictions
        ]
        filtered_references = [
            [span for span in spans if span.label == category] for spans in references
        ]
        result = SpanMetrics.evaluate(
            filtered_predictions,
            filtered_references,
        )
        result["category"] = category
        return result
