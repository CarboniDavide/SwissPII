from swisspii.core.engine import PIIEngine
from swisspii.detectors.neural_adapter import NeuralDetectorAdapter
from swisspii.ml.neural_detector import NeuralNERDetector


def main() -> None:
    neural = NeuralNERDetector(
        "models/swisspii-baseline-v0.1"
    )

    engine = PIIEngine([
        NeuralDetectorAdapter(neural),
    ])

    text = "Marie Dupont habite à Lausanne."

    entities = engine.detect(text)

    for entity in entities:
        print(
            f"{entity.type}: {entity.value!r} "
            f"({entity.start}, {entity.end})"
        )

    assert len(entities) == 2
    assert entities[0].type == "PERSON"
    assert entities[1].type == "CITY"

    print("End-to-end integration successful")


if __name__ == "__main__":
    main()