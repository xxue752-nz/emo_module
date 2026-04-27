from __future__ import annotations

import re


NEGATION_WORDS = {
    "不",
    "没",
    "没有",
    "不是",
    "never",
    "not",
    "no",
    "n't",
}


def _tokenize(text: str) -> set[str]:
    parts = re.findall(r"[\w\u4e00-\u9fff]+", text.lower())
    return {p for p in parts if len(p) > 1}


def _has_negation(text: str) -> bool:
    t = text.lower()
    return any(w in t for w in NEGATION_WORDS)


def context_contradiction_score(current_text: str, context_texts: list[str]) -> int:
    """Estimate contradiction risk from current utterance vs recent context.

    Returns 0-100 where larger means stronger contradiction signal.
    """
    if not current_text.strip() or not context_texts:
        return 0

    cur_tokens = _tokenize(current_text)
    if not cur_tokens:
        return 0
    cur_neg = _has_negation(current_text)

    max_score = 0.0
    for ctx in context_texts[-3:]:
        if not ctx.strip():
            continue
        ctx_tokens = _tokenize(ctx)
        if not ctx_tokens:
            continue
        ctx_neg = _has_negation(ctx)

        overlap = len(cur_tokens & ctx_tokens) / max(1, len(cur_tokens | ctx_tokens))
        # Strongest contradiction pattern in lightweight setting:
        # high lexical overlap + opposite negation polarity.
        neg_flip = 1.0 if cur_neg != ctx_neg else 0.0
        score = 100.0 * (0.75 * overlap * neg_flip + 0.25 * overlap * (1.0 - neg_flip))
        max_score = max(max_score, score)

    return int(max(0, min(100, round(max_score))))


def context_relation_scores(current_text: str, context_texts: list[str]) -> dict[str, float]:
    """Return lightweight contradiction/non-contradiction scores in [0, 1]."""
    contradiction_100 = context_contradiction_score(current_text, context_texts)
    contradiction = max(0.0, min(1.0, contradiction_100 / 100.0))
    non_contradiction = max(0.0, min(1.0, 1.0 - contradiction))
    return {
        "contradiction": round(contradiction, 4),
        "non_contradiction": round(non_contradiction, 4),
    }
