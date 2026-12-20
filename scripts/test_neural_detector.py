from swisspii.ml.neural_detector import NeuralNERDetector


def main() -> None:
    detector = NeuralNERDetector("models/swisspii-baseline-v0.1")

    text = "Marie Dupont habite à Lausanne."

    entities = detector.detect(text)

    for entity in entities:
        value = text[entity.start : entity.end]

        print(f"{entity.label}: {value!r} ({entity.start}, {entity.end})")


if __name__ == "__main__":
    main()
