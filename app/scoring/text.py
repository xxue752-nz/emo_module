from __future__ import annotations

import re

from app.utils.audio_math import score_from_normalized

POS_WORDS = {
    "ok",
    "fine",
    "great",
    "good",
    "happy",
    "love",
    "nice",
    "excellent",
    "awesome",
    "glad",
    "calm",
}
NEG_WORDS = {
    "bad",
    "angry",
    "upset",
    "sad",
    "awful",
    "terrible",
    "hate",
    "annoyed",
    "frustrated",
    "worried",
}
CERTAIN_WORDS = {
    "definitely",
    "sure",
    "certainly",
    "clearly",
    "exactly",
    "must",
}
UNCERTAIN_WORDS = {
    "maybe",
    "perhaps",
    "probably",
    "guess",
    "unsure",
    "might",
}
DENIAL_WORDS = {"never", "not", "no", "n't", "cannot", "can't", "dont", "don't"}
EVASIVE_WORDS = {"idk", "whatever", "not sure", "i don't know", "hard to say"}
NEGATORS = {"not", "no", "never", "n't", "cannot", "can't", "dont", "don't"}
POS_PHRASES = {"feel good", "all good", "no problem"}
NEG_PHRASES = {"not good", "feel bad", "can't stand", "so upset"}
UNCERTAIN_PHRASES = {"i think", "i guess", "not sure", "hard to say"}
DENIAL_PHRASES = {"i don't", "i dont", "not really", "never did", "can't", "cannot"}
EVASIVE_PHRASES = {"i don't know", "i dont know", "not sure", "hard to say", "whatever"}


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z']+", text.lower())


def _count_token_hits(tokens: list[str], lexicon: set[str]) -> int:
    token_set = set(tokens)
    return sum(1 for w in lexicon if w in token_set)


def _count_phrase_hits(text: str, lexicon: set[str]) -> int:
    t = text.lower()
    return sum(t.count(w) for w in lexicon)


def _token_count(text: str) -> int:
    chunks = re.findall(r"[a-zA-Z']+", text.lower())
    return max(1, len(chunks))


def score_text(transcript: str) -> dict[str, int]:
    t = transcript.strip().lower()
    if not t:
        return {
            "text_valence": 50,
            "certainty": 30,
            "denial_strength": 0,
            "evasiveness": 20,
        }

    n = _token_count(t)
    tokens = _tokenize(t)

    pos = _count_token_hits(tokens, POS_WORDS) + _count_phrase_hits(t, POS_PHRASES)
    neg = _count_token_hits(tokens, NEG_WORDS) + _count_phrase_hits(t, NEG_PHRASES)
    cert = _count_token_hits(tokens, CERTAIN_WORDS)
    uncert = _count_token_hits(tokens, UNCERTAIN_WORDS) + _count_phrase_hits(t, UNCERTAIN_PHRASES)
    denial = _count_token_hits(tokens, DENIAL_WORDS) + _count_phrase_hits(t, DENIAL_PHRASES)
    evasive = _count_token_hits(tokens, EVASIVE_WORDS) + _count_phrase_hits(t, EVASIVE_PHRASES)

    # Negation-aware polarity flip in local windows (up to 3 tokens back).
    for i, tok in enumerate(tokens):
        window = tokens[max(0, i - 3) : i]
        has_local_neg = any(w in NEGATORS for w in window)
        if tok in POS_WORDS and has_local_neg:
            pos = max(0, pos - 1)
            neg += 1
        if tok in NEG_WORDS and has_local_neg:
            neg = max(0, neg - 1)
            pos += 1

    valence_norm = 0.5 + (pos - neg) / (2.2 * n)
    certainty_norm = 0.45 + (cert - uncert) / (2.2 * n)
    denial_norm = min(1.0, denial / max(1.2, 0.45 * n))
    evasive_norm = min(1.0, evasive / max(1.0, 0.35 * n))

    return {
        "text_valence": score_from_normalized(max(0.0, min(1.0, valence_norm))),
        "certainty": score_from_normalized(max(0.0, min(1.0, certainty_norm))),
        "denial_strength": score_from_normalized(denial_norm),
        "evasiveness": score_from_normalized(evasive_norm),
    }
