from transformers import AutoTokenizer


def main() -> None:
    model_name = "FacebookAI/xlm-roberta-base"

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        use_fast=True,
    )

    text = "Marie Dupont habite à Lausanne."

    encoded = tokenizer(
        text,
        return_offsets_mapping=True,
        add_special_tokens=True,
    )

    tokens = tokenizer.convert_ids_to_tokens(encoded["input_ids"])

    print(f"Fast tokenizer: {tokenizer.is_fast}")
    print(f"Text: {text}\n")

    for token, (start, end) in zip(tokens, encoded["offset_mapping"], strict=True):
        fragment = text[start:end]

        print(f"{token!r:20} offset=({start}, {end}) text={fragment!r}")


if __name__ == "__main__":
    main()
