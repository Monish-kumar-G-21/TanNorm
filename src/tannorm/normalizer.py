"""
TanNorm — Main Pipeline
-----------------------
    raw text
       |
       +-- (1) extract_intensity()      emphasis captured BEFORE it is destroyed
       |
       +-- (2) rule_normalize()         noise strip + elongation collapse
       |
       +-- (3) variant dictionary       spelling variants -> canonical form
       |
       v
    TanNormOutput(normalized_text, intensity_features, tokens_changed)

The ordering is the whole point of the contribution: step 1 must precede steps
2-3, otherwise the sentiment-intensity signal is lost in cleanup.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .intensity import IntensityFeatures, extract_intensity
from .rules import rule_normalize, phonetic_skeleton
from .variant_dict import load_dictionary, mine_variants, save_dictionary


@dataclass
class TanNormOutput:
    raw: str
    normalized: str
    intensity: IntensityFeatures
    tokens_changed: list[tuple[str, str]] = field(default_factory=list)

    @property
    def normalized_with_intensity(self) -> str:
        """Text form used by the transformer for ablation variant (3)."""
        return f"{self.intensity.as_token()} {self.normalized}".strip()


class TanNorm:
    """
    Usage
        tn = TanNorm()
        tn.fit(train_texts)               # mines the variant dictionary
        out = tn.transform("semmaaa nalla padam!!!")
        print(out.normalized, out.intensity.intensity_score)
    """

    def __init__(
        self,
        dictionary: dict[str, str] | None = None,
        use_dictionary: bool = True,
        use_rules: bool = True,
        use_intensity: bool = True,
        fallback_to_skeleton: bool = False,
    ):
        self.dictionary = dictionary or {}
        self.use_dictionary = use_dictionary
        self.use_rules = use_rules
        self.use_intensity = use_intensity
        # If True, unseen tokens are replaced by their phonetic skeleton.
        # Aggressive; off by default because it hurts readability of the demo.
        self.fallback_to_skeleton = fallback_to_skeleton
        self.clusters: list[dict] = []

    # ------------------------------------------------------------------ fit
    def fit(self, texts: list[str], min_freq: int = 1, max_edit_distance: int = 2):
        mapping, clusters = mine_variants(
            texts, min_freq=min_freq, max_edit_distance=max_edit_distance
        )
        self.dictionary = mapping
        self.clusters = clusters
        return self

    def save(self, out_dir: str | Path):
        save_dictionary(self.dictionary, self.clusters, Path(out_dir))
        return self

    @classmethod
    def from_dictionary_file(cls, path: str | Path, **kw) -> "TanNorm":
        return cls(dictionary=load_dictionary(Path(path)), **kw)

    # ------------------------------------------------------------ transform
    def transform(self, text: str) -> TanNormOutput:
        raw = "" if text is None else str(text)

        intensity = extract_intensity(raw) if self.use_intensity else IntensityFeatures()

        tokens = rule_normalize(raw) if self.use_rules else raw.lower().split()

        changed: list[tuple[str, str]] = []
        out_tokens: list[str] = []
        for tok in tokens:
            new = tok
            if self.use_dictionary and tok in self.dictionary:
                new = self.dictionary[tok]
            elif self.fallback_to_skeleton:
                new = phonetic_skeleton(tok)
            if new != tok:
                changed.append((tok, new))
            out_tokens.append(new)

        return TanNormOutput(
            raw=raw,
            normalized=" ".join(out_tokens),
            intensity=intensity,
            tokens_changed=changed,
        )

    def transform_many(self, texts) -> list[TanNormOutput]:
        return [self.transform(t) for t in texts]

    # ------------------------------------------------------ convenience API
    def normalize(self, text: str) -> str:
        return self.transform(text).normalized

    def stats(self) -> dict:
        return {
            "dictionary_size": len(self.dictionary),
            "clusters": len(self.clusters),
            "largest_cluster": max((len(c["variants"]) for c in self.clusters), default=0),
        }
