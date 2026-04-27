from __future__ import annotations

import shutil
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download


ROOT = Path(__file__).resolve().parents[1]


def download_repo_files(repo_id: str, repo_type: str, out_dir: Path, files: list[str]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in files:
        try:
            hf_hub_download(
                repo_id=repo_id,
                repo_type=repo_type,
                filename=name,
                local_dir=str(out_dir),
            )
        except Exception:
            # Some repos don't contain all formats (e.g., no safetensors); skip.
            continue


def download_with_fallbacks(
    repo_id: str,
    repo_type: str,
    out_dir: Path,
    required_alternatives: list[list[str]],
    optional_files: list[str],
) -> None:
    api = HfApi()
    repo_files = set(api.list_repo_files(repo_id=repo_id, repo_type=repo_type))
    chosen: list[str] = []
    for options in required_alternatives:
        pick = next((f for f in options if f in repo_files), None)
        if pick is None:
            raise RuntimeError(f"{repo_id}: none of required files exist: {options}")
        chosen.append(pick)
    chosen.extend([f for f in optional_files if f in repo_files])
    download_repo_files(repo_id=repo_id, repo_type=repo_type, out_dir=out_dir, files=chosen)


def maybe_remove(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)


def main() -> None:
    # 1) ASR: switch to tiny multilingual faster-whisper.
    download_with_fallbacks(
        repo_id="Systran/faster-whisper-tiny",
        repo_type="model",
        out_dir=ROOT / "models/asr/faster-whisper-tiny",
        required_alternatives=[
            ["config.json"],
            ["model.bin"],
            ["tokenizer.json"],
            ["vocabulary.txt"],
        ],
        optional_files=["README.md", ".gitattributes"],
    )

    # 2) NLI: keep MiniLM but only minimal files (no ONNX/OpenVINO duplicates).
    download_with_fallbacks(
        repo_id="cross-encoder/nli-MiniLM2-L6-H768",
        repo_type="model",
        out_dir=ROOT / "models/nli/nli-minilm2-l6-h768-small",
        required_alternatives=[
            ["config.json"],
            ["model.safetensors", "pytorch_model.bin"],
            ["tokenizer.json"],
            ["vocab.json"],
            ["merges.txt"],
        ],
        optional_files=["tokenizer_config.json", "special_tokens_map.json", "README.md", ".gitattributes"],
    )

    # 3) Text emotion: compact DistilRoBERTa minimal files.
    download_with_fallbacks(
        repo_id="j-hartmann/emotion-english-distilroberta-base",
        repo_type="model",
        out_dir=ROOT / "models/text/emotion-distilroberta-small",
        required_alternatives=[
            ["config.json"],
            ["model.safetensors", "pytorch_model.bin"],
            ["tokenizer.json"],
            ["vocab.json"],
            ["merges.txt"],
        ],
        optional_files=["tokenizer_config.json", "special_tokens_map.json", "README.md", ".gitattributes"],
    )

    # 4) Remove large superseded model folders.
    maybe_remove(ROOT / "models/asr/faster-whisper-small")
    maybe_remove(ROOT / "models/nli/mdeberta-v3-base-mnli-xnli")
    maybe_remove(ROOT / "models/nli/nli-minilm2-l6-h768")
    maybe_remove(ROOT / "models/text/emotion-english-distilroberta-base")

    print("Switched to small model set.")


if __name__ == "__main__":
    main()
