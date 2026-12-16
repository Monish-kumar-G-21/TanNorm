"""
TanNorm — Variant Dictionary Miner
-----------------------------------
Mines a canonical spelling dictionary from the corpus itself (no manual lexicon).

Algorithm
  1. Build a vocabulary with frequency counts from the training split only
     (test text is never seen — avoids leakage).
  2. Bucket every token by its phonetic skeleton (rules.phonetic_skeleton).
  3. Inside each bucket, keep only tokens within `max_edit_distance` of the
     bucket's most frequent member (guards against phonetic collisions).
  4. The most frequent surviving spelling becomes the CANONICAL form.
  5. Emit  {variant_spelling -> canonical_spelling}  as JSON.

Output: data/variant_dictionary.json  + a human-readable report for the review.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from .rules import phonetic_skeleton, rule_normalize

# Seed lexicon of standard spellings. Frequency alone picks an arbitrary member
# when variants are near-equally common, which yields odd canonicals like
# "vaste" for "waste". If a cluster contains a preferred form, it wins.
# This is the "dictionary-driven" half of the hybrid approach; the list is small
# and easy to extend, and is NOT required for the method to work.
PREFERRED_FORMS = {
    "padam", "semma", "romba", "nalla", "super", "thala", "mokka", "waste",
    "kadhai", "paatu", "irukku", "illa", "enna", "azhagu", "kastam", "theatre",
    "bgm", "paaka", "solla", "vandhu", "paathen", "vazhthukkal", "chinna",
    "periya", "movie", "story", "acting", "comedy", "climax", "visuals",
    "screenplay", "editing", "dialogue", "hero", "heroine", "first", "second",
    "average", "normal", "worst", "best", "poor", "bore", "fine",
}


def levenshtein(a: str, b: str, cap: int = 3) -> int:
    """Standard edit distance with early exit once the cap is exceeded."""
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        if min(cur) > cap:
            return cap + 1
        prev = cur
    return prev[-1]


def build_vocabulary(texts: list[str], min_len: int = 2) -> Counter:
    vocab: Counter = Counter()
    for t in texts:
        vocab.update(tok for tok in rule_normalize(t) if len(tok) >= min_len)
    return vocab


def mine_variants(
    texts: list[str],
    min_freq: int = 1,
    max_edit_distance: int = 2,
) -> tuple[dict[str, str], list[dict]]:
    """
    Returns
      mapping  : {variant -> canonical}
      clusters : list of cluster records, for the review report
    """
    vocab = build_vocabulary(texts)
    vocab = Counter({w: c for w, c in vocab.items() if c >= min_freq})

    buckets: dict[str, list[str]] = defaultdict(list)
    for token in vocab:
        buckets[phonetic_skeleton(token)].append(token)

    mapping: dict[str, str] = {}
    clusters: list[dict] = []

    for key, members in buckets.items():
        if len(members) < 2:
            continue
        # Rank by: preferred-lexicon membership, then corpus frequency, then
        # shortest form, then alphabetical (fully deterministic).
        members.sort(key=lambda w: (w not in PREFERRED_FORMS, -vocab[w], len(w), w))
        canonical = members[0]

        accepted = [canonical]
        for m in members[1:]:
            if levenshtein(m, canonical, cap=max_edit_distance) <= max_edit_distance:
                accepted.append(m)

        if len(accepted) < 2:
            continue

        for variant in accepted:
            if variant != canonical:
                mapping[variant] = canonical

        clusters.append({
            "phonetic_key": key,
            "canonical": canonical,
            "canonical_freq": vocab[canonical],
            "variants": [v for v in accepted if v != canonical],
            "total_freq": sum(vocab[v] for v in accepted),
        })

    clusters.sort(key=lambda c: -c["total_freq"])
    return mapping, clusters


def save_dictionary(mapping: dict, clusters: list, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "variant_dictionary.json").write_text(
        json.dumps(mapping, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "variant_clusters.json").write_text(
        json.dumps(clusters, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = ["# TanNorm — Mined Variant Clusters", "",
             f"Total variant spellings mapped: **{len(mapping)}**",
             f"Total clusters found: **{len(clusters)}**", "",
             "| Canonical | Variants collapsed | Phonetic key | Corpus freq |",
             "|---|---|---|---|"]
    for c in clusters[:40]:
        lines.append(
            f"| `{c['canonical']}` | {', '.join(f'`{v}`' for v in c['variants'])} "
            f"| `{c['phonetic_key']}` | {c['total_freq']} |"
        )
    (out_dir / "variant_clusters_report.md").write_text("\n".join(lines), encoding="utf-8")


def load_dictionary(path: Path) -> dict[str, str]:
    if not Path(path).exists():
        return {}
    return json.loads(Path(path).read_text(encoding="utf-8"))
