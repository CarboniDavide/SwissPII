import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from swisspii.datasets.generator import DatasetEntity, DatasetSample  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "evaluate_v03", Path(__file__).resolve().parents[1] / "scripts" / "evaluate_v03.py"
)
assert spec is not None and spec.loader is not None
evaluate_v03 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluate_v03)


def test_invalid_bio_is_excluded_and_reported(monkeypatch, tmp_path):
    class Tokenizer:
        def __call__(self, text, **kwargs):
            return {
                "input_ids": [0, 2 if text == "bad" else 1, 0],
                "attention_mask": [1, 1, 1],
                "offset_mapping": [(0, 0), (0, len(text)), (0, 0)],
                "special_tokens_mask": [1, 0, 1],
            }

    class Model:
        config = SimpleNamespace(
            id2label={0: "O", 1: "B-PERSON", 2: "I-PERSON"}, num_labels=3
        )

        def eval(self):
            return self

        def __call__(self, input_ids, attention_mask):
            return SimpleNamespace(
                logits=torch.nn.functional.one_hot(input_ids, num_classes=3).float()
            )

    def sample(sample_id, text):
        return DatasetSample(
            id=sample_id,
            language="en",
            text=text,
            entities=(DatasetEntity("PERSON", 0, len(text)),),
        )

    test_samples = [sample("good", "good"), sample("bad", "bad")]
    benchmark = [sample("challenge", "different")]
    monkeypatch.setattr(
        evaluate_v03.AutoTokenizer, "from_pretrained", lambda *a, **k: Tokenizer()
    )
    monkeypatch.setattr(
        evaluate_v03.AutoModelForTokenClassification,
        "from_pretrained",
        lambda *a, **k: Model(),
    )
    monkeypatch.setattr(
        evaluate_v03.GeneralizationBenchmark, "build_v4", lambda self: benchmark
    )
    monkeypatch.setattr(
        evaluate_v03.SyntheticDatasetBuilder,
        "build_v6",
        lambda self: {"train": [], "validation": [], "test": test_samples},
    )
    monkeypatch.setattr(sys, "argv", ["evaluate_v03", "--model-dir", str(tmp_path)])

    evaluate_v03.main()
    report = json.loads((tmp_path / "evaluation.json").read_text(encoding="utf-8"))
    result = report["groups"]["synthetic_test"]["en"]
    assert result["evaluated_samples"] == 1
    assert result["excluded_invalid_bio_samples"] == 1
    assert result["overall"]["tp"] == 1
    assert result["overall"]["fn"] == 0
