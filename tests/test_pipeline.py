from __future__ import annotations

from app.pipeline import EmotionConsistencyPipeline
from app.schemas import AnalyzeRequest


def test_pipeline_output_shape() -> None:
    pipeline = EmotionConsistencyPipeline()

    req = AnalyzeRequest(
        utterance_id="u1",
        transcript="我没事，真的。",
        user_id="tester",
        sample_rate=16000,
        duration_seconds=2.0,
        audio_samples=[0.01, -0.02, 0.03, -0.01] * 4000,
    )

    out = pipeline.infer(req)

    assert out.utterance_id == "u1"
    assert len(out.audio_emotion) == 2
    assert len(out.context_emotion) == 2
    assert all(v in {-1, 0, 1} for v in out.audio_emotion)
    assert all(v in {-1, 0, 1} for v in out.context_emotion)
    assert isinstance(out.emotion_comparison.audio_vs_context_consistent, bool)
    assert isinstance(out.emotion_comparison.contradiction_or_sarcasm, bool)
    assert 0 <= out.final_result.credibility_risk <= 100
    assert out.final_result.risk_level in {"Low", "Mild", "Moderate", "High"}
    assert len(out.evidence) >= 1
    assert 0.0 <= out.context_scores.contradiction <= 1.0
    assert 0.0 <= out.context_scores.non_contradiction <= 1.0
    assert out.final_assessment.credibility_risk == out.final_result.credibility_risk
    assert 0 <= out.final_assessment.confidence <= 100
    assert 0 <= out.final_assessment.uncertainty <= 100
    assert out.final_assessment.fusion_mode in {"xgb", "rule"}
