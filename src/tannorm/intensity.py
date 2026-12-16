"""
TanNorm — Intensity Feature Extraction
--------------------------------------
Generic text cleanup collapses "semmaaaa" -> "semma" and throws the emphasis away.
TanNorm extracts that emphasis FIRST as a numeric intensity signal, then lets the
normalizer collapse the spelling. This is the "preserve sentiment-intensity signal"
half of the contribution described in the project abstract.

Signals captured:
  1. Character elongation      semmaaaa, nallaaa, sooooper
  2. Repeated punctuation      !!!, ???, !!!???
  3. Shouting / caps ratio     SEMMA WASTE
  4. Emoji / emoticon density  😍😍😍, :-)))
  5. Intensifier lexicon hits  semma, romba, ultimate, waste, mokka
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, asdict

# 3+ repeats of the same character (2 repeats is legitimate in romanized Tamil:
# "nalla", "semma", "pudhu" — so the threshold is deliberately 3).
ELONGATION_RE = re.compile(r"(\w)\1{2,}", re.UNICODE)
REPEAT_PUNCT_RE = re.compile(r"([!?.])\1{1,}")
WORD_RE = re.compile(r"[A-Za-z\u0B80-\u0BFF]+")

# Romanized-Tamil + English intensifiers that carry sentiment strength.
INTENSIFIER_LEXICON = {
    "semma", "sema", "romba", "romba_va", "rombha", "super", "sooper", "ultimate",
    "mass", "thala", "kalakkal", "adipoli", "vera", "level", "goosebumps",
    "waste", "mokka", "chumma", "bore", "worst", "best", "kevalam", "paithiyam",
    "awesome", "trash", "fire", "legend", "hype",
}

POSITIVE_EMOJI = "😍🥰😘😊😁😂🤣👏🔥💯❤️💖✨🙌👍"
NEGATIVE_EMOJI = "😡🤬😭😢👎💔😤🙄😒😫😩"


@dataclass
class IntensityFeatures:
    """Numeric emphasis signal pulled out of the raw text before normalization."""

    elongation_count: int = 0        # how many elongated tokens
    elongation_max_run: int = 0      # longest repeat run e.g. "aaaaa" -> 5
    repeat_punct_count: int = 0      # "!!!" "???"
    caps_ratio: float = 0.0          # fraction of ALL-CAPS words
    exclam_count: int = 0
    question_count: int = 0
    emoji_pos: int = 0
    emoji_neg: int = 0
    intensifier_hits: int = 0
    intensity_score: float = 0.0     # single scalar in [0, 1]

    def as_dict(self) -> dict:
        return asdict(self)

    def as_vector(self) -> list[float]:
        """Ordered numeric vector for the ML feature matrix."""
        return [
            self.elongation_count,
            self.elongation_max_run,
            self.repeat_punct_count,
            self.caps_ratio,
            self.exclam_count,
            self.question_count,
            self.emoji_pos,
            self.emoji_neg,
            self.intensifier_hits,
            self.intensity_score,
        ]

    @staticmethod
    def feature_names() -> list[str]:
        return [
            "elongation_count", "elongation_max_run", "repeat_punct_count",
            "caps_ratio", "exclam_count", "question_count",
            "emoji_pos", "emoji_neg", "intensifier_hits", "intensity_score",
        ]

    def as_token(self) -> str:
        """
        Discretised token so a transformer can consume the intensity signal by
        simple text prepending: "[INT=3] inniku semma happy ah iruken"
        """
        bucket = min(4, int(self.intensity_score * 5))
        return f"[INT={bucket}]"


def _max_run(text: str) -> int:
    best = run = 1
    for a, b in zip(text, text[1:]):
        run = run + 1 if a == b and a.isalnum() else 1
        best = max(best, run)
    return best if len(text) > 1 else 0


def _count_emoji(text: str, table: str) -> int:
    return sum(1 for ch in text if ch in table)


def extract_intensity(text: str) -> IntensityFeatures:
    """Extract emphasis features from RAW (un-normalized) text."""
    if not isinstance(text, str) or not text.strip():
        return IntensityFeatures()

    text = unicodedata.normalize("NFC", text)
    words = WORD_RE.findall(text)

    elong_tokens = [w for w in words if ELONGATION_RE.search(w)]
    max_run = max((_max_run(w) for w in elong_tokens), default=0)

    caps_words = [w for w in words if len(w) > 2 and w.isupper()]
    caps_ratio = len(caps_words) / len(words) if words else 0.0

    lower_words = {w.lower() for w in words}
    # strip elongation before lexicon lookup so "semmaaa" still matches "semma"
    collapsed = {ELONGATION_RE.sub(r"\1", w) for w in lower_words}
    hits = len((lower_words | collapsed) & INTENSIFIER_LEXICON)

    f = IntensityFeatures(
        elongation_count=len(elong_tokens),
        elongation_max_run=max_run,
        repeat_punct_count=len(REPEAT_PUNCT_RE.findall(text)),
        caps_ratio=round(caps_ratio, 4),
        exclam_count=text.count("!"),
        question_count=text.count("?"),
        emoji_pos=_count_emoji(text, POSITIVE_EMOJI),
        emoji_neg=_count_emoji(text, NEGATIVE_EMOJI),
        intensifier_hits=hits,
    )

    # Weighted, squashed to [0,1]. Weights chosen so a single strong cue
    # (e.g. "semmaaaaa") already registers ~0.4 and multiple cues saturate.
    raw = (
        0.22 * min(f.elongation_count, 3)
        + 0.06 * min(f.elongation_max_run, 6)
        + 0.15 * min(f.repeat_punct_count, 3)
        + 0.40 * f.caps_ratio
        + 0.08 * min(f.exclam_count, 4)
        + 0.10 * min(f.emoji_pos + f.emoji_neg, 4)
        + 0.18 * min(f.intensifier_hits, 3)
    )
    f.intensity_score = round(min(1.0, raw / 2.2), 4)
    return f


if __name__ == "__main__":
    demo = [
        "Inniku semmaaaa happy ah iruken!!! 😍😍",
        "padam ok ok tha irunthuchu",
        "WASTE MOVIE romba mokka da 😡",
    ]
    for d in demo:
        print(f"\n{d}\n  -> {extract_intensity(d).as_dict()}")
