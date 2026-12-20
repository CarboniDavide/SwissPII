from pathlib import Path

import torch
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
)

from swisspii.ml.span_decoder import SpanDecoder


class NeuralNERDetector:
    """Optional neural NER detector using a local model."""

    def __init__(self, model_path: str):
        path = Path(model_path)

        if not path.is_dir():
            raise ValueError("Model directory does not exist")

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(path),
            use_fast=True,
            local_files_only=True,
        )

        self.model = AutoModelForTokenClassification.from_pretrained(
            str(path),
            local_files_only=True,
        )

        self.model.eval()

        labels = tuple(
            self.model.config.id2label[index]
            for index in range(self.model.config.num_labels)
        )

        self.decoder = SpanDecoder(labels)

    def detect(self, text: str):
        if not isinstance(text, str):
            raise TypeError("Text must be a string")

        if not text.strip():
            return []

        encoded = self.tokenizer(
            text,
            return_offsets_mapping=True,
            return_special_tokens_mask=True,
            truncation=False,
        )

        inputs = {
            "input_ids": torch.tensor([encoded["input_ids"]]),
            "attention_mask": torch.tensor([encoded["attention_mask"]]),
        }

        with torch.inference_mode():
            outputs = self.model(**inputs)

        predicted_ids = outputs.logits.argmax(dim=-1)[0].tolist()

        return self.decoder.decode(
            label_ids=predicted_ids,
            offsets=encoded["offset_mapping"],
            special_mask=encoded["special_tokens_mask"],
        )
