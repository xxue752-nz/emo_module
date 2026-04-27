# emo_module

GitHub-ready lightweight multimodal emotion consistency module.

This package includes:

- runnable API code (`app/`)
- training/inference scripts (`scripts/`)
- tests (`tests/`)
- lightweight runtime models (`models/`) with large files excluded for GitHub compatibility
- trained emotion heads + trained fusion model

This package intentionally **does not include raw datasets**.

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[audio,ml]"
python scripts/download_runtime_models.py
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Why download step is required:

- GitHub has a 100MB file limit; some base model files are larger than that.
- This repo keeps all code + trained heads/fusion, and downloads large base models on demand.

## API

- `GET /health`
- `POST /analyze`

Example:

```bash
curl -X POST "http://127.0.0.1:8000/analyze" \
  -H "Content-Type: application/json" \
  -d '{
    "utterance_id": "demo_001",
    "transcript": "",
    "audio_file_path": "samples/demo.wav",
    "language": "en",
    "user_id": "demo_user"
  }'
```

## Output (core fields)

- `audio_emotion`: `[Arousal, Valence]`, each in `{-1,0,1}`
- `context_emotion`: `[Arousal, Valence]`, each in `{-1,0,1}`
- `emotion_comparison`: consistency / contradiction-or-sarcasm signal
- `final_result`: risk score and risk level

## Included Models

Already included in repo:

- Trained fusion model: `models/fusion_xgb.json`
- Trained emotion heads:
  - `models/emotion_heads/audio_arousal_xgb.json`
  - `models/emotion_heads/audio_valence_xgb.json`
  - `models/emotion_heads/context_arousal_xgb.json`
  - `models/emotion_heads/context_valence_xgb.json`

Downloaded by `scripts/download_runtime_models.py`:

- ASR: `models/asr/faster-whisper-tiny`
- NLI small files: `models/nli/nli-minilm2-l6-h768-small`
- Text emotion small files: `models/text/emotion-distilroberta-small`

## Train Scripts

- `scripts/train_msp_fusion.py`
- `scripts/train_emotion_heads.py`

Both expect local parquet shards under `data/msp_podcast_raw/data`.

## Test

```bash
source .venv/bin/activate
PYTHONPATH=. pytest -q
```

## Notes

- This system outputs **risk and consistency signals**, not truth/lie judgments.
- For robust research metrics, use speaker-independent train/val/test splits.
