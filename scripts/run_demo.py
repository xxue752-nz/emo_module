from __future__ import annotations

import json
from random import gauss

from app.pipeline import EmotionConsistencyPipeline
from app.schemas import AnalyzeRequest


def main() -> None:
    pipeline = EmotionConsistencyPipeline()

    # Build a tiny synthetic waveform-like sample
    samples = [gauss(0, 0.04) for _ in range(16000 * 3)]

    req = AnalyzeRequest(
        utterance_id="utt_0135",
        transcript="我没生气，真的没事。",
        user_id="demo_user",
        sample_rate=16000,
        duration_seconds=3.0,
        audio_samples=samples,
    )

    result = pipeline.infer(req)
    print(json.dumps(result.model_dump(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
