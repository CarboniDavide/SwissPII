import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi, create_repo


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Publish a SwissPII model checkpoint to Hugging Face."
    )
    parser.add_argument(
        "--repo",
        required=True,
        help="Hugging Face repository ID, for example Niniteddu/swisspii-baseline-v0.2",
    )
    parser.add_argument(
        "--model-dir",
        default="models/swisspii-baseline-v0.2",
    )
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN is required")

    model_dir = Path(args.model_dir)
    if not model_dir.is_dir():
        raise SystemExit(f"Model directory not found: {model_dir}")

    required = ("config.json", "tokenizer.json")
    missing = [name for name in required if not (model_dir / name).is_file()]
    if missing:
        raise SystemExit(f"Missing model artifacts: {', '.join(missing)}")

    weight_files = (
        model_dir / "model.safetensors",
        model_dir / "pytorch_model.bin",
    )
    if not any(path.is_file() for path in weight_files):
        raise SystemExit("Missing model weights")

    api = HfApi(token=token)
    create_repo(
        repo_id=args.repo,
        repo_type="model",
        private=args.private,
        exist_ok=True,
        token=token,
    )
    api.upload_folder(
        folder_path=str(model_dir),
        repo_id=args.repo,
        repo_type="model",
        commit_message="Publish SwissPII Baseline v0.2 Experimental",
    )
    license_path = Path("LICENSE")
    if license_path.is_file():
        api.upload_file(
            path_or_fileobj=str(license_path),
            path_in_repo="LICENSE",
            repo_id=args.repo,
            repo_type="model",
            commit_message="Add MIT license",
        )
    print(f"Published: https://huggingface.co/{args.repo}")


if __name__ == "__main__":
    main()
