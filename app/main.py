from __future__ import annotations

from fastapi import FastAPI

from app.adapters.asr import asr_loaded
from app.pipeline import EmotionConsistencyPipeline
from app.schemas import AnalyzeRequest, AnalyzeResponse, HealthResponse
from app.settings import settings

app = FastAPI(title="Lightweight Emotion Consistency Service", version="0.1.0")
pipeline = EmotionConsistencyPipeline()


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    xgb_loaded = pipeline.fusion_engine._xgb is not None
    return HealthResponse(
        status="ok",
        asr_model_dir=str(settings.asr_model_dir),
        asr_loaded=asr_loaded(),
        fusion_mode_default="xgb" if xgb_loaded else "rule",
        xgb_model_path=str(settings.xgb_model_path),
        xgb_loaded=xgb_loaded,
    )


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(payload: AnalyzeRequest) -> AnalyzeResponse:
    return pipeline.infer(payload)
