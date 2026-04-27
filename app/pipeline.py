from __future__ import annotations

import wave

import numpy as np

from app.adapters.asr import transcribe
from app.models.emotion_features import build_audio_head_features, build_context_head_features
from app.adapters.vad import split_with_vad
from app.models.baseline import BaselineStore
from app.models.emotion_heads import EmotionHeads
from app.scoring.audio import score_audio
from app.scoring.consistency import score_consistency
from app.scoring.context import context_contradiction_score, context_relation_scores
from app.scoring.fusion import FusionEngine
from app.scoring.quality import estimate_audio_quality
from app.scoring.text import score_text
from app.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    AudioScores,
    ConsistencyScores,
    ContextScores,
    EmotionComparison,
    FinalAssessment,
    FinalResult,
    TextScores,
)
from app.settings import settings


class EmotionConsistencyPipeline:
    def __init__(self) -> None:
        self.baseline_store = BaselineStore(alpha=settings.baseline_alpha)
        self.fusion_engine = FusionEngine(settings.xgb_model_path)
        self.emotion_heads = EmotionHeads(settings.emotion_head_model_dir)

    def infer(self, req: AnalyzeRequest) -> AnalyzeResponse:
        audio_samples = req.audio_samples
        sample_rate = req.sample_rate
        duration_seconds = req.duration_seconds
        profile = self.baseline_store.get(req.user_id)
        baseline_ready = profile.initialized

        audio_loaded_ok = False
        if not audio_samples and req.audio_file_path:
            audio_samples, sample_rate = self._load_wav_mono(req.audio_file_path)
            audio_loaded_ok = bool(audio_samples) and sample_rate > 0
            if duration_seconds <= 0 and audio_samples and sample_rate > 0:
                duration_seconds = len(audio_samples) / sample_rate

        transcript = req.transcript.strip()
        if not transcript and (req.audio_file_path or audio_samples):
            transcript = self._transcribe_request(req)

        if duration_seconds <= 0 and audio_samples and sample_rate > 0:
            duration_seconds = len(audio_samples) / sample_rate

        has_audio_input = bool(audio_samples) and sample_rate > 0
        if req.audio_file_path and not has_audio_input:
            audio_loaded_ok = False
        elif req.audio_file_path:
            audio_loaded_ok = True
        has_transcript = bool(transcript.strip())
        has_context = bool(req.context_texts)

        audio_quality, quality_flags = estimate_audio_quality(audio_samples, sample_rate)
        audio_valid_for_scoring = has_audio_input and audio_quality >= 45 and "missing_audio" not in quality_flags
        audio_valid_for_baseline = (
            has_audio_input
            and audio_quality >= 60
            and "short_utterance" not in quality_flags
            and "missing_audio" not in quality_flags
            and "very_low_energy" not in quality_flags
            and "too_much_silence" not in quality_flags
        )

        if audio_valid_for_scoring:
            audio_scores = score_audio(audio_samples, sample_rate, transcript, duration_seconds)
        else:
            audio_scores = self._neutral_audio_scores()

        text_scores_raw = score_text(transcript)
        context_contradiction = context_contradiction_score(transcript, req.context_texts)
        context_scores = context_relation_scores(transcript, req.context_texts)
        consistency = score_consistency(audio_scores, text_scores_raw, context_contradiction=context_contradiction)
        baseline_deviation = self.baseline_store.deviation(req.user_id, audio_scores, text_scores_raw)
        consistency["baseline_deviation"] = baseline_deviation

        utterance_short = duration_seconds < 0.8 or "short_utterance" in quality_flags
        fusion = self.fusion_engine.predict(
            audio_scores,
            text_scores_raw,
            consistency,
            context_contradiction=context_scores["contradiction"],
            audio_quality=audio_quality,
            has_transcript=has_transcript,
            has_context=has_context,
            baseline_ready=baseline_ready,
            utterance_short=utterance_short,
        )
        evidence = self._build_evidence(
            audio_scores,
            text_scores_raw,
            consistency,
            fusion.credibility_risk,
            context_contradiction=context_scores["contradiction"],
            quality_flags=quality_flags,
            audio_valid_for_scoring=audio_valid_for_scoring,
        )

        should_update_baseline = (
            audio_valid_for_baseline
            and len(transcript.split()) >= 3
        )
        if should_update_baseline:
            self.baseline_store.update(req.user_id, audio_scores, text_scores_raw)

        text_scores = {
            "text_valence": text_scores_raw["text_valence"],
            "text_certainty": text_scores_raw["certainty"],
            "denial_strength": text_scores_raw["denial_strength"],
            "evasiveness": text_scores_raw["evasiveness"],
        }
        audio_features = self._audio_head_features(audio_scores, text_scores_raw)
        context_features = self._context_head_features(audio_scores, text_scores_raw, context_scores["contradiction"])
        head_pred = self.emotion_heads.predict(audio_features=audio_features, context_features=context_features)
        if head_pred is not None:
            audio_emotion = head_pred.audio_emotion
            context_emotion = head_pred.context_emotion
        else:
            audio_emotion = self._build_audio_emotion_pair(audio_scores)
            context_emotion = self._build_context_emotion_pair(
                text_scores=text_scores_raw,
                contradiction=context_scores["contradiction"],
                audio_scores=audio_scores,
            )
        emotion_comparison = self._build_emotion_comparison(
            audio_emotion=audio_emotion,
            context_emotion=context_emotion,
            context_contradiction=context_scores["contradiction"],
        )

        return AnalyzeResponse(
            utterance_id=req.utterance_id,
            transcript=transcript,
            audio_emotion=audio_emotion,
            context_emotion=context_emotion,
            emotion_comparison=EmotionComparison(**emotion_comparison),
            audio_scores=AudioScores(**audio_scores),
            text_scores=TextScores(**text_scores),
            context_scores=ContextScores(**context_scores),
            consistency_scores=ConsistencyScores(**consistency),
            final_result=FinalResult(
                credibility_risk=fusion.credibility_risk,
                risk_level=fusion.risk_level,
            ),
            final_assessment=FinalAssessment(
                credibility_risk=fusion.credibility_risk,
                risk_level=fusion.risk_level,
                confidence=fusion.confidence,
                uncertainty=fusion.uncertainty,
                quality_flags=quality_flags + self._analysis_flags(
                    has_audio_input=has_audio_input,
                    audio_loaded_ok=audio_loaded_ok or not req.audio_file_path,
                    audio_quality_ok=audio_quality >= 45,
                    has_transcript=has_transcript,
                    has_context=has_context,
                    baseline_ready=baseline_ready,
                    audio_valid_for_scoring=audio_valid_for_scoring,
                    should_update_baseline=should_update_baseline,
                    fusion_mode=fusion.fusion_mode,
                ),
                evidence=evidence,
                fusion_mode=fusion.fusion_mode,
            ),
            evidence=evidence,
            timestamp=AnalyzeResponse.now_iso(),
        )

    @staticmethod
    def _neutral_audio_scores() -> dict[str, int]:
        return {
            "arousal": 50,
            "tension": 45,
            "stability": 55,
            "hesitation": 50,
        }

    @staticmethod
    def _to_tri_state(score_0_100: float, low: float = 40.0, high: float = 60.0) -> int:
        if score_0_100 <= low:
            return -1
        if score_0_100 >= high:
            return 1
        return 0

    @classmethod
    def _build_audio_emotion_pair(cls, audio_scores: dict[str, int]) -> list[int]:
        arousal_0_100 = 0.55 * audio_scores["arousal"] + 0.45 * audio_scores["tension"]
        audio_valence = 0.65 * audio_scores["stability"] + 0.35 * (100 - audio_scores["tension"])
        return [
            cls._to_tri_state(arousal_0_100, low=settings.audio_arousal_low, high=settings.audio_arousal_high),
            cls._to_tri_state(audio_valence, low=settings.audio_valence_low, high=settings.audio_valence_high),
        ]

    @staticmethod
    def _audio_head_features(audio_scores: dict[str, int], text_scores: dict[str, int]) -> list[float]:
        return build_audio_head_features(audio_scores, text_scores)

    @classmethod
    def _build_context_emotion_pair(
        cls,
        text_scores: dict[str, int],
        contradiction: float,
        audio_scores: dict[str, int],
    ) -> list[int]:
        # Text/context arousal proxy: low certainty + stronger denial implies more arousal.
        text_context_arousal = 0.7 * (100 - text_scores["certainty"]) + 0.3 * text_scores["denial_strength"]
        audio_arousal = 0.55 * audio_scores["arousal"] + 0.45 * audio_scores["tension"]
        # Reduce contextual valence under stronger contradiction signals.
        text_context_valence = text_scores["text_valence"] - 25.0 * contradiction
        audio_valence = 0.65 * audio_scores["stability"] + 0.35 * (100 - audio_scores["tension"])
        w = max(0.0, min(1.0, float(settings.context_audio_blend)))
        context_arousal = w * audio_arousal + (1.0 - w) * text_context_arousal
        context_valence = w * audio_valence + (1.0 - w) * text_context_valence
        return [
            cls._to_tri_state(context_arousal, low=settings.context_arousal_low, high=settings.context_arousal_high),
            cls._to_tri_state(context_valence, low=settings.context_valence_low, high=settings.context_valence_high),
        ]

    @staticmethod
    def _context_head_features(audio_scores: dict[str, int], text_scores: dict[str, int], contradiction: float) -> list[float]:
        return build_context_head_features(audio_scores, text_scores, contradiction)

    @staticmethod
    def _build_emotion_comparison(
        audio_emotion: list[int],
        context_emotion: list[int],
        context_contradiction: float,
    ) -> dict[str, bool | str]:
        arousal_conflict = audio_emotion[0] * context_emotion[0] == -1
        valence_conflict = audio_emotion[1] * context_emotion[1] == -1
        contradiction_or_sarcasm = (
            arousal_conflict
            or valence_conflict
            or context_contradiction >= 0.6
            or (audio_emotion[1] == -1 and context_emotion[1] == 1)
        )
        consistent = not contradiction_or_sarcasm
        if contradiction_or_sarcasm:
            note = "audio/context emotional mismatch detected (possible contradiction or sarcasm)"
        else:
            note = "audio/context emotional trend is broadly consistent"
        return {
            "audio_vs_context_consistent": consistent,
            "contradiction_or_sarcasm": contradiction_or_sarcasm,
            "arousal_conflict": arousal_conflict,
            "valence_conflict": valence_conflict,
            "note": note,
        }

    @staticmethod
    def _analysis_flags(
        has_audio_input: bool,
        audio_loaded_ok: bool,
        audio_quality_ok: bool,
        has_transcript: bool,
        has_context: bool,
        baseline_ready: bool,
        audio_valid_for_scoring: bool,
        should_update_baseline: bool,
        fusion_mode: str,
    ) -> list[str]:
        flags: list[str] = []
        if not has_audio_input:
            flags.append("has_audio_input:false")
        if not audio_loaded_ok:
            flags.append("audio_loaded_ok:false")
        if not audio_quality_ok:
            flags.append("audio_quality_ok:false")
        if not has_transcript:
            flags.append("has_transcript:false")
        if not has_context:
            flags.append("has_context:false")
        if not baseline_ready:
            flags.append("baseline_ready:false")
        if not audio_valid_for_scoring:
            flags.append("audio_valid_for_scoring:false")
        if not should_update_baseline:
            flags.append("baseline_update_skipped:true")
        flags.append(f"fusion_mode:{fusion_mode}")
        return flags

    @staticmethod
    def _load_wav_mono(audio_file_path: str) -> tuple[list[float], int]:
        try:
            with wave.open(audio_file_path, "rb") as wf:
                n_channels = wf.getnchannels()
                sample_width = wf.getsampwidth()
                sample_rate = wf.getframerate()
                n_frames = wf.getnframes()
                raw = wf.readframes(n_frames)
        except Exception:
            return [], 16000

        if sample_width == 1:
            x = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
            x = (x - 128.0) / 128.0
        elif sample_width == 2:
            x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        elif sample_width == 4:
            x = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            return [], sample_rate

        if n_channels > 1:
            x = x.reshape(-1, n_channels).mean(axis=1)
        return x.tolist(), sample_rate

    @staticmethod
    def _transcribe_request(req: AnalyzeRequest) -> str:
        if req.audio_file_path:
            return transcribe(audio_file_path=req.audio_file_path, language=req.language)

        chunks = split_with_vad(req.audio_samples, req.sample_rate)
        texts: list[str] = []
        for c in chunks:
            text = transcribe(samples=c, sample_rate=req.sample_rate, language=req.language)
            if text:
                texts.append(text)
        return " ".join(texts).strip()

    @staticmethod
    def _build_evidence(
        audio_scores: dict[str, int],
        text_scores: dict[str, int],
        consistency_scores: dict[str, int],
        risk: int,
        context_contradiction: float = 0.0,
        quality_flags: list[str] | None = None,
        audio_valid_for_scoring: bool = True,
    ) -> list[str]:
        out: list[str] = []
        q = set(quality_flags or [])
        poor_audio = bool(q & {"missing_audio", "very_low_energy", "too_much_silence", "possible_clipping"})

        if text_scores["denial_strength"] > 70 and audio_scores["tension"] > 60:
            if poor_audio or not audio_valid_for_scoring:
                out.append("strong denial language observed; vocal evidence is limited by audio quality")
            else:
                out.append("strong denial language with elevated vocal tension")
        if audio_valid_for_scoring and not poor_audio and (audio_scores["stability"] < 45 or audio_scores["hesitation"] > 60):
            out.append("low stability or high hesitation detected in speaking style")
        elif poor_audio:
            out.append("audio quality is limited; vocal evidence may be unreliable")
        if consistency_scores["emotion_consistency"] < 40:
            out.append("verbal valence and vocal stress show low emotion consistency")
        if consistency_scores["baseline_deviation"] > 55:
            out.append("current speaking pattern deviates from personal baseline")
        if context_contradiction > 0.6:
            out.append("current utterance shows possible contradiction with recent context")
        if risk >= 75:
            out.append("multi-factor fusion indicates high credibility risk")

        if not out:
            out.append("no major inconsistency signal detected")
        return out
