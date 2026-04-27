from __future__ import annotations

from datetime import datetime, timezone
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class AudioScores(BaseModel):
    arousal: int = Field(ge=0, le=100)
    tension: int = Field(ge=0, le=100)
    stability: int = Field(ge=0, le=100)
    hesitation: int = Field(ge=0, le=100)


class TextScores(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    text_valence: int = Field(ge=0, le=100)
    text_certainty: int = Field(ge=0, le=100, alias="certainty")
    denial_strength: int = Field(ge=0, le=100)
    evasiveness: int = Field(ge=0, le=100)


class ConsistencyScores(BaseModel):
    emotion_consistency: int = Field(ge=0, le=100)
    certainty_consistency: int = Field(ge=0, le=100)
    baseline_deviation: int = Field(ge=0, le=100)


class FinalResult(BaseModel):
    credibility_risk: int = Field(ge=0, le=100)
    risk_level: str


class ContextScores(BaseModel):
    contradiction: float = Field(ge=0.0, le=1.0)
    non_contradiction: float = Field(ge=0.0, le=1.0)


class FinalAssessment(BaseModel):
    credibility_risk: int = Field(ge=0, le=100)
    risk_level: str
    confidence: int = Field(ge=0, le=100)
    uncertainty: int = Field(ge=0, le=100)
    fusion_mode: str
    quality_flags: List[str]
    evidence: List[str]


class EmotionComparison(BaseModel):
    audio_vs_context_consistent: bool
    contradiction_or_sarcasm: bool
    arousal_conflict: bool
    valence_conflict: bool
    note: str


class AnalyzeRequest(BaseModel):
    utterance_id: str
    transcript: str = ""
    context_texts: List[str] = Field(default_factory=list)
    user_id: str = "default"
    audio_file_path: Optional[str] = None
    language: Optional[str] = None
    sample_rate: int = 16000
    duration_seconds: float = 0.0
    audio_samples: List[float] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_inputs(self) -> "AnalyzeRequest":
        has_transcript = bool(self.transcript.strip())
        has_audio_file = bool(self.audio_file_path)
        has_audio_samples = bool(self.audio_samples)
        if not (has_transcript or has_audio_file or has_audio_samples):
            raise ValueError("At least one of transcript, audio_file_path, or audio_samples must be provided.")
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be > 0.")
        if self.duration_seconds < 0:
            raise ValueError("duration_seconds must be >= 0.")
        return self


class AnalyzeResponse(BaseModel):
    utterance_id: str
    transcript: str
    audio_emotion: List[int] = Field(min_length=2, max_length=2)
    context_emotion: List[int] = Field(min_length=2, max_length=2)
    emotion_comparison: EmotionComparison
    audio_scores: AudioScores
    text_scores: TextScores
    context_scores: ContextScores
    consistency_scores: ConsistencyScores
    final_result: FinalResult
    final_assessment: FinalAssessment
    evidence: List[str]
    timestamp: str

    @staticmethod
    def now_iso() -> str:
        return datetime.now(tz=timezone.utc).isoformat()


class HealthResponse(BaseModel):
    status: str = "ok"
    asr_model_dir: str = ""
    asr_loaded: bool = False
    fusion_mode_default: str = "rule"
    xgb_model_path: str = ""
    xgb_loaded: bool = False
