import torch


class SwissPIITrainer:
    """Minimal trainer for token classification."""

    def __init__(
        self,
        model,
        optimizer,
        device: str = "cpu",
    ):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.device = device

    def train_epoch(self, dataloader) -> float:
        self.model.train()
        total_loss = 0.0
        steps = 0

        for batch in dataloader:
            batch = {key: value.to(self.device) for key, value in batch.items()}

            self.optimizer.zero_grad(set_to_none=True)

            outputs = self.model(**batch)
            loss = outputs.loss

            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")

            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            steps += 1

        if steps == 0:
            raise ValueError("Empty training dataloader")

        return total_loss / steps

    @torch.no_grad()
    def evaluate_loss(self, dataloader) -> float:
        self.model.eval()
        total_loss = 0.0
        steps = 0

        for batch in dataloader:
            batch = {key: value.to(self.device) for key, value in batch.items()}

            outputs = self.model(**batch)
            loss = outputs.loss

            if not torch.isfinite(loss):
                raise ValueError("Non-finite validation loss")

            total_loss += loss.item()
            steps += 1

        if steps == 0:
            raise ValueError("Empty validation dataloader")

        return total_loss / steps
