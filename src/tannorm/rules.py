"""
TanNorm — Rule-Based Normalization Layer
----------------------------------------
Romanized Tamil has no fixed orthography, so one Tamil word appears in many
Latin spellings:

    semma / sema / semmaa / cemma          (semma = "very / awesome")
    vazhthukkal / valthukkal / vaazhthukal (vazhthukkal = "congratulations")
    padam / patam / badam                  (padam = "movie")

These rules deterministically map every variant onto a canonical *phonetic skeleton*
so the transformer sees one token instead of five. Rule order matters and is
documented inline — this is the "rule-based normalization" component of TanNorm.
"""

from __future__ import annotations

import re
import unicodedata

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#(\w+)")
HTML_RE = re.compile(r"&\w+;|<[^>]+>")
NUMBER_RE = re.compile(r"\b\d+\b")
MULTISPACE_RE = re.compile(r"\s+")
ELONG_RE = re.compile(r"(\w)\1{2,}")
PUNCT_KEEP_RE = re.compile(r"[^\w\s\u0B80-\u0BFF]")

# --- Stage A: retroflex / plosive collapse -------------------------------
# Tamil has phonemes English lacks; writers pick arbitrary Latin digraphs.
# We collapse each equivalence class to a single canonical symbol.
RETROFLEX_RULES: list[tuple[str, str]] = [
    (r"zh", "l"),      # vazhi / vali / vazi     -> vali   (ழ -> l class)
    (r"lzh", "l"),
    (r"zz", "l"),
    (r"tth", "t"),     # kattham / katham        -> katam
    (r"th", "t"),      # thala / tala            -> tala
    (r"dh", "d"),      # pudhu / pudu            -> pudu
    (r"ddh", "d"),
    (r"kh", "k"),      # khadhai / kadai         -> kadai
    (r"gh", "g"),
    (r"ph", "p"),
    (r"bh", "b"),
    (r"sh", "s"),      # kushi / kusi            -> kusi
    (r"ch", "s"),      # chinna / sinna          -> sinna
    (r"jh", "j"),
    (r"nj", "n"),
    (r"ng", "n"),
    (r"nn", "n"),
    (r"mm", "m"),
    (r"ll", "l"),
    (r"tt", "t"),
    (r"kk", "k"),
    (r"pp", "p"),
    (r"cc", "k"),
    (r"ss", "s"),
]

# --- Stage B: voiced/unvoiced neutralisation ------------------------------
# Tamil does not phonemically distinguish these; romanizers use both freely.
VOICING_RULES: list[tuple[str, str]] = [
    (r"b", "p"),       # badam / padam          -> patam
    (r"g", "k"),       # gadhai / kadai         -> katai
    (r"d", "t"),       # dhool / thool          -> tul
    (r"j", "s"),
    (r"z", "s"),
    (r"f", "p"),
    (r"v", "w"),
    (r"c", "k"),
]

# --- Stage C: vowel length neutralisation ---------------------------------
VOWEL_RULES: list[tuple[str, str]] = [
    (r"aa+", "a"),     # semmaa / semma
    (r"ee+", "i"),     # keetu / kitu
    (r"ii+", "i"),
    (r"oo+", "u"),     # sooper / super
    (r"uu+", "u"),
    (r"ei", "e"),
    (r"ai", "e"),      # kadai / kade
    (r"ay", "e"),
    (r"au", "o"),
    (r"ou", "o"),
    (r"y$", "i"),      # romby / rombi
]

# Words that must NOT be phonetically mangled (English carrier words that
# already have stable spelling and are frequent in code-mixed text).
PROTECTED = {
    "movie", "song", "music", "scene", "hero", "heroine", "story", "director",
    "acting", "comedy", "love", "review", "trailer", "teaser", "theatre",
    "like", "views", "super", "waste", "best", "worst", "good", "bad", "nice",
    "the", "is", "are", "and", "not", "but", "very", "this", "that", "was",
}


def _map_emoji(text: str) -> str:
    """
    Emoji carry sentiment CONTENT, so TanNorm keeps them — as canonical tokens,
    not as raw glyphs. (Their *count* is emphasis, and that is the intensity
    module's job, not this one.) Deleting them here would make the normalized
    variant strictly weaker than raw text, which would confound the ablation.
    """
    from .intensity import POSITIVE_EMOJI, NEGATIVE_EMOJI

    out = []
    for ch in text:
        if ch in POSITIVE_EMOJI:
            out.append(" emojipos ")
        elif ch in NEGATIVE_EMOJI:
            out.append(" emojineg ")
        else:
            out.append(ch)
    return "".join(out)


def strip_noise(text: str) -> str:
    """Remove URLs, mentions, HTML entities; unwrap hashtags; canonicalise emoji."""
    text = unicodedata.normalize("NFC", str(text))
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = HTML_RE.sub(" ", text)
    text = HASHTAG_RE.sub(r" \1 ", text)          # keep the hashtag word
    text = NUMBER_RE.sub(" ", text)
    text = _map_emoji(text)
    text = PUNCT_KEEP_RE.sub(" ", text)           # punctuation -> intensity module
    return MULTISPACE_RE.sub(" ", text).strip().lower()


def collapse_elongation(token: str) -> str:
    """semmaaaa -> semma. Run AFTER intensity extraction, never before."""
    return ELONG_RE.sub(r"\1\1", token)           # keep max 2, vowel rules fix the rest


def phonetic_skeleton(token: str) -> str:
    """
    Reduce a romanized-Tamil token to a canonical phonetic key.
    Used both for normalization and for clustering variants in the dictionary miner.
    """
    if token in PROTECTED:
        return token
    t = collapse_elongation(token)
    for pat, rep in RETROFLEX_RULES:
        t = re.sub(pat, rep, t)
    for pat, rep in VOWEL_RULES:
        t = re.sub(pat, rep, t)
    for pat, rep in VOICING_RULES:
        t = re.sub(pat, rep, t)
    t = re.sub(r"(\w)\1+", r"\1", t)              # final de-duplication
    t = re.sub(r"h", "", t)                        # stray aspiration
    return t or token


def rule_normalize(text: str) -> list[str]:
    """Full rule layer: noise strip -> tokenize -> elongation collapse."""
    cleaned = strip_noise(text)
    return [collapse_elongation(tok) for tok in cleaned.split() if tok]


if __name__ == "__main__":
    variants = ["semma", "sema", "semmaa", "cemma", "semmaaaa",
                "vazhthukkal", "valthukkal", "vaazhthukal",
                "padam", "patam", "badam", "paadam"]
    for v in variants:
        print(f"{v:16s} -> {phonetic_skeleton(v)}")
