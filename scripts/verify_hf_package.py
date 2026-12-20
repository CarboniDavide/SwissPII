from pathlib import Path


def main() -> None:
    model_dir = Path("models/swisspii-baseline-v0.2")
    required = (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "README.md",
    )
    missing = [name for name in required if not (model_dir / name).is_file()]
    if missing:
        raise SystemExit(
            "Hugging Face package incomplete; missing: " + ", ".join(missing)
        )

    if not any(
        (model_dir / name).is_file()
        for name in ("model.safetensors", "pytorch_model.bin")
    ):
        raise SystemExit("Hugging Face package is missing model weights")

    license_copy = Path("LICENSE")
    if not license_copy.is_file():
        raise SystemExit("LICENSE is missing")

    print(f"Hugging Face package ready: {model_dir}")


if __name__ == "__main__":
    main()
