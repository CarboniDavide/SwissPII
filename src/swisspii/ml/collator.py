from torch.nn.utils.rnn import pad_sequence


class TokenBatchCollator:
    """Dynamically pad token-classification batches."""

    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, batch: list[dict]) -> dict:
        if not batch:
            raise ValueError("Cannot collate an empty batch")

        return {
            "input_ids": pad_sequence(
                [item["input_ids"] for item in batch],
                batch_first=True,
                padding_value=self.pad_token_id,
            ),
            "attention_mask": pad_sequence(
                [item["attention_mask"] for item in batch],
                batch_first=True,
                padding_value=0,
            ),
            "labels": pad_sequence(
                [item["labels"] for item in batch],
                batch_first=True,
                padding_value=-100,
            ),
        }
