from swisspii.core.engine import PIIEngine
from swisspii.detectors.regex_detector import RegexDetector


def main():
    engine = PIIEngine(detectors=[RegexDetector()])

    text = (
        "Contactez Marie Dupont à marie@example.com. "
        "Son numéro AVS est 756.0000.0000.02."
    )

    for entity in engine.detect(text):
        print(entity)


if __name__ == "__main__":
    main()
