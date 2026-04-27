from __future__ import annotations

import shutil
import stat
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download


ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"


def _download_required_with_fallbacks(repo_id: str, repo_type: str, out_dir: Path, required_groups: list[list[str]]) -> None:
    repo_files = set(HfApi().list_repo_files(repo_id=repo_id, repo_type=repo_type))
    out_dir.mkdir(parents=True, exist_ok=True)
    for group in required_groups:
        pick = next((x for x in group if x in repo_files), None)
        if pick is None:
            raise RuntimeError(f"{repo_id}: none of {group} exists")
        hf_hub_download(repo_id=repo_id, repo_type=repo_type, filename=pick, local_dir=str(out_dir))


def _download_tiny_asr() -> None:
    repo_id = "Systran/faster-whisper-tiny"
    _download_required_with_fallbacks(
        repo_id=repo_id,
        repo_type="model",
        out_dir=MODELS / "asr/faster-whisper-tiny",
        required_groups=[
            ["config.json"],
            ["model.bin"],
            ["tokenizer.json"],
            ["vocabulary.txt"],
        ],
    )


def _download_small_nli() -> None:
    _download_required_with_fallbacks(
        repo_id="cross-encoder/nli-MiniLM2-L6-H768",
        repo_type="model",
        out_dir=MODELS / "nli/nli-minilm2-l6-h768-small",
        required_groups=[
            ["config.json"],
            ["model.safetensors", "pytorch_model.bin"],
            ["tokenizer.json"],
            ["vocab.json"],
            ["merges.txt"],
        ],
    )


def _download_small_text_emotion() -> None:
    _download_required_with_fallbacks(
        repo_id="j-hartmann/emotion-english-distilroberta-base",
        repo_type="model",
        out_dir=MODELS / "text/emotion-distilroberta-small",
        required_groups=[
            ["config.json"],
            ["pytorch_model.bin", "model.safetensors"],
            ["tokenizer.json"],
            ["vocab.json"],
            ["merges.txt"],
        ],
    )


def _remove_if_exists(path: Path) -> None:
    if path.exists():
        def _onerror(func, p, exc_info):
            try:
                Path(p).chmod(stat.S_IWRITE | stat.S_IREAD | stat.S_IEXEC)
                func(p)
            except Exception:
                pass

        shutil.rmtree(path, onerror=_onerror)


def _safe_du(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    return total


def _fmt_size(n: int) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    v = float(n)
    u = 0
    while v >= 1024 and u < len(units) - 1:
        v /= 1024
        u += 1
    return f"{v:.2f}{units[u]}"


def main() -> None:
    # Keep tiny ASR + compact emotion/NLI models under 1GB target.
    _download_tiny_asr()
    _download_small_nli()
    _download_small_text_emotion()

    # Remove optional/heavy model folders.
    _remove_if_exists(MODELS / "asr/faster-whisper-small")
    _remove_if_exists(MODELS / "asr/sherpa-onnx")
    _remove_if_exists(MODELS / "nli/mdeberta-v3-base-mnli-xnli")
    _remove_if_exists(MODELS / "nli/nli-minilm2-l6-h768")
    _remove_if_exists(MODELS / "text/emotion-english-distilroberta-base")

    # Optional: remove cloned VAD repo (currently not required by runtime path).
    _remove_if_exists(MODELS / "vad")

    # Build a minimal deploy folder with only runtime essentials.
    deploy_dir = ROOT / "deploy_1gb"
    if deploy_dir.exists():
        shutil.rmtree(deploy_dir)
    deploy_dir.mkdir(parents=True, exist_ok=True)

    for rel in ["app", "models", "pyproject.toml", "README.md", "Dockerfile"]:
        src = ROOT / rel
        dst = deploy_dir / rel
        if src.is_dir():
            shutil.copytree(src, dst)
        elif src.exists():
            shutil.copy2(src, dst)

    size_models = _safe_du(ROOT / "models")
    size_deploy = _safe_du(deploy_dir)
    print("1GB mode enabled.")
    print(f"models size: { _fmt_size(size_models) }")
    print(f"deploy_1gb size: { _fmt_size(size_deploy) }")
    if size_deploy <= 1024**3:
        print("OK: deploy bundle is within 1GB.")
    else:
        print("WARN: deploy bundle exceeds 1GB.")


if __name__ == "__main__":
    main()
