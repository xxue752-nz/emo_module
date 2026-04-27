from __future__ import annotations

from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"


def download_with_fallbacks(
    repo_id: str,
    repo_type: str,
    out_dir: Path,
    required_alternatives: list[list[str]],
    optional_files: list[str] | None = None,
) -> None:
    optional_files = optional_files or []
    api = HfApi()
    repo_files = set(api.list_repo_files(repo_id=repo_id, repo_type=repo_type))

    out_dir.mkdir(parents=True, exist_ok=True)
    chosen: list[str] = []
    for options in required_alternatives:
        pick = next((f for f in options if f in repo_files), None)
        if pick is None:
            raise RuntimeError(f"{repo_id}: none of required files exist: {options}")
        chosen.append(pick)
    chosen.extend([f for f in optional_files if f in repo_files])

    for f in chosen:
        hf_hub_download(
            repo_id=repo_id,
            repo_type=repo_type,
            filename=f,
            local_dir=str(out_dir),
        )
    print(f"ok: {repo_id} -> {out_dir}")


def main() -> None:
    download_with_fallbacks(
        repo_id="Systran/faster-whisper-tiny",
        repo_type="model",
        out_dir=MODELS / "asr/faster-whisper-tiny",
        required_alternatives=[
            ["config.json"],
            ["model.bin"],
            ["tokenizer.json"],
            ["vocabulary.txt"],
        ],
    )

    download_with_fallbacks(
        repo_id="cross-encoder/nli-MiniLM2-L6-H768",
        repo_type="model",
        out_dir=MODELS / "nli/nli-minilm2-l6-h768-small",
        required_alternatives=[
            ["config.json"],
            ["model.safetensors", "pytorch_model.bin"],
            ["tokenizer.json"],
            ["vocab.json"],
            ["merges.txt"],
        ],
    )

    download_with_fallbacks(
        repo_id="j-hartmann/emotion-english-distilroberta-base",
        repo_type="model",
        out_dir=MODELS / "text/emotion-distilroberta-small",
        required_alternatives=[
            ["config.json"],
            ["model.safetensors", "pytorch_model.bin"],
            ["tokenizer.json"],
            ["vocab.json"],
            ["merges.txt"],
        ],
    )

    print("runtime model download complete")


if __name__ == "__main__":
    main()
