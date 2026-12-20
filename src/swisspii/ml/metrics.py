from seqeval.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)


class NERMetrics:
    """Evaluate entity-level NER predictions."""

    def __init__(self, labels: tuple[str, ...]):
        self.labels = labels

    def evaluate(self, predictions, references) -> dict:
        predicted_tags = []
        reference_tags = []

        for predicted, reference in zip(predictions, references, strict=True):
            predicted_sequence = []
            reference_sequence = []

            for prediction_id, reference_id in zip(predicted, reference, strict=True):
                if reference_id == -100:
                    continue

                predicted_sequence.append(self.labels[prediction_id])
                reference_sequence.append(self.labels[reference_id])

            predicted_tags.append(predicted_sequence)
            reference_tags.append(reference_sequence)

        return {
            "precision": precision_score(reference_tags, predicted_tags),
            "recall": recall_score(reference_tags, predicted_tags),
            "f1": f1_score(reference_tags, predicted_tags),
            "report": classification_report(
                reference_tags,
                predicted_tags,
                output_dict=True,
            ),
        }
