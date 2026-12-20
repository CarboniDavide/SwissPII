from swisspii.ml.span_metrics import EntitySpan


class SpanDecoder:
    """Decode BIO token labels into original character spans."""

    def __init__(self, labels: tuple[str, ...], strict: bool = True):
        self.labels = labels
        self.strict = strict
        self.invalid_transitions: list[dict] = []

    def decode(
        self,
        label_ids: list[int],
        offsets: list[tuple[int, int]],
        special_mask: list[int],
    ) -> list[EntitySpan]:
        if not (len(label_ids) == len(offsets) == len(special_mask)):
            raise ValueError("Inconsistent sequence lengths")

        self.invalid_transitions = []

        entities = []
        current_label = None
        current_start = None
        current_end = None

        def close_entity():
            nonlocal current_label, current_start, current_end

            if current_label is not None:
                entities.append(
                    EntitySpan(
                        label=current_label,
                        start=current_start,
                        end=current_end,
                    )
                )

            current_label = None
            current_start = None
            current_end = None

        for label_id, (start, end), is_special in zip(
            label_ids,
            offsets,
            special_mask,
            strict=True,
        ):
            if is_special or start == end or label_id == -100:
                close_entity()
                continue

            if start < 0 or end <= start:
                raise ValueError("Invalid token offsets")

            tag = self.labels[label_id]

            if tag == "O":
                close_entity()
                continue

            prefix, entity_label = tag.split("-", 1)

            if prefix == "B":
                close_entity()
                current_label = entity_label
                current_start = start
                current_end = end

            elif prefix == "I":
                if current_label != entity_label:
                    detail = {
                        "tag": tag,
                        "start": start,
                        "end": end,
                        "reason": "Invalid I-tag transition",
                    }
                    self.invalid_transitions.append(detail)
                    if self.strict:
                        raise ValueError("Invalid I-tag transition")
                    close_entity()
                    continue

                current_end = end

            else:
                raise ValueError(f"Invalid BIO tag: {tag}")

        close_entity()
        return entities
