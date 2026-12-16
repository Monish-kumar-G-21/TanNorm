"""
Builds data/sample_tamil_english.csv — the SEED dataset for the Review-1 demo.

WHY THIS EXISTS
---------------
DravidianCodeMix (Chakravarthi et al., 2020) needs a manual download and is not
redistributable, so this script generates a structurally faithful stand-in so the
pipeline is runnable out of the box.

It is built to be REALISTICALLY HARD, not a toy:
  * compositional  — sentiment comes from combining aspect + polarity clauses,
                     not from class-specific templates
  * overlapping    — the same filler clauses appear in every class
  * ambiguous      — short single-clause comments are genuinely under-determined
  * noisy labels   — ~7% label noise, as in real crowd-annotated corpora
  * imbalanced     — skewed toward Positive, like the real corpus
  * heavy spelling variation — every Tamil content word has 3-6 romanizations,
                     which is exactly the noise TanNorm is designed to remove

Swap in the real corpus any time:
    python scripts/01_build_dictionary.py --input data/tamil_train.tsv
    python scripts/02_run_ablation.py     --input data/tamil_train.tsv
"""

import csv
import random
from pathlib import Path

random.seed(23)  # reproducible for the review

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "sample_tamil_english.csv"

# ---------------------------------------------------------------------------
# Every key = ONE underlying Tamil/English word, written many ways.
# This is the variation TanNorm must collapse.
# ---------------------------------------------------------------------------
V = {
    "semma":   ["semma", "sema", "semmaa", "cemma", "semmma", "shemma"],
    "romba":   ["romba", "rombha", "rompa", "rombaa"],
    "padam":   ["padam", "patam", "badam", "paadam", "padamm"],
    "nalla":   ["nalla", "nala", "nallaa", "nnalla", "nalaa"],
    "super":   ["super", "sooper", "supper", "supar", "zuper"],
    "thala":   ["thala", "tala", "thalaa", "dhala"],
    "mokka":   ["mokka", "moka", "mokkai", "mokkaa"],
    "waste":   ["waste", "west", "waaste", "vaste"],
    "kadhai":  ["kadhai", "kadai", "kathai", "kadhaii", "kathaii"],
    "paatu":   ["paatu", "patu", "paattu", "paadu", "pattu"],
    "irukku":  ["irukku", "iruku", "irukkuu", "erukku", "irukk"],
    "illa":    ["illa", "ila", "illai", "illae", "ille"],
    "enna":    ["enna", "ena", "ennaa", "enn"],
    "azhagu":  ["azhagu", "alagu", "azagu", "aalagu"],
    "kastam":  ["kastam", "kashtam", "kasttam"],
    "theatre": ["theatre", "theater", "tiyetar", "theatr"],
    "bgm":     ["bgm", "bgmm"],
    "paaka":   ["paaka", "paka", "paarka", "paarkka"],
    "solra":   ["solra", "solla", "sollra", "solraa"],
    "vandhu":  ["vandhu", "vandu", "vanthu", "vanthuu"],
    "paathen": ["paathen", "pathen", "parthen", "paarthen"],
}


def w(k):
    return random.choice(V[k])


def fill(s):
    return s.format(**{k: w(k) for k in V})


# Aspects talked about — shared across ALL classes (this creates overlap)
ASPECTS = ["{kadhai}", "{bgm}", "acting", "direction", "climax", "comedy",
           "{paatu}", "visuals", "screenplay", "hero", "heroine", "first half",
           "second half", "editing", "dialogue"]

POS_CLAUSE = [
    "{semma} {irukku}", "{super}", "{nalla} {irukku}", "{semma} level",
    "{azhagu}ah {irukku}", "top class", "next level", "{semma} feel",
    "goosebumps {vandhu}duchu", "{romba} {nalla}", "mass",
]
NEG_CLAUSE = [
    "{mokka}", "{waste}", "{nalla} {illa}", "{romba} bore",
    "{kastam}", "worst", "time {waste}", "{romba} {mokka}",
    "poor", "{illa}ve {illa}", "disappointing",
]
NEU_CLAUSE = [
    "ok", "paravala", "average", "normal", "ok ok", "so so",
    "sappa", "fine", "pathukalam",
]
QUESTION = [
    "{padam} eppo release", "ticket {irukku}ah", "ott la {enna} date",
    "review {enna} {solra}", "runtime {enna}", "booking start aacha",
    "{theatre} la {irukku}ah", "{padam} {paaka} worth ah",
    "{bgm} composer yaaru", "{padam} hit ah flop ah",
]
FILLER = [
    "{padam} {paaka} {vandhu}", "{theatre} la {paathen}", "friends kooda {vandhu}",
    "yesterday {paathen}", "family {vandhu} {paaka}", "{padam} pathi {solra}",
    "matinee show", "fdfs {paathen}", "night show {paathen}",
]


def clause(pool):
    return fill(random.choice(pool))


def aspect():
    return fill(random.choice(ASPECTS))


def build_positive():
    n = random.choice([1, 1, 2, 2, 3])
    parts = []
    for _ in range(n):
        parts.append(f"{aspect()} {clause(POS_CLAUSE)}"
                     if random.random() < 0.6 else clause(POS_CLAUSE))
    if random.random() < 0.35:
        parts.insert(random.randrange(len(parts) + 1), clause(FILLER))
    if random.random() < 0.12:            # weak positive, easy to confuse
        parts.append(clause(NEU_CLAUSE))
    return ", ".join(parts)


def build_negative():
    n = random.choice([1, 1, 2, 2, 3])
    parts = []
    for _ in range(n):
        parts.append(f"{aspect()} {clause(NEG_CLAUSE)}"
                     if random.random() < 0.6 else clause(NEG_CLAUSE))
    if random.random() < 0.35:
        parts.insert(random.randrange(len(parts) + 1), clause(FILLER))
    if random.random() < 0.12:
        parts.append(clause(NEU_CLAUSE))
    return ", ".join(parts)


def build_neutral():
    r = random.random()
    if r < 0.45:
        parts = [clause(QUESTION)]
    elif r < 0.70:
        parts = [f"{aspect()} {clause(NEU_CLAUSE)}"]
    else:
        parts = [clause(FILLER)]
    if random.random() < 0.30:
        parts.append(clause(NEU_CLAUSE) if random.random() < 0.5 else clause(QUESTION))
    return ", ".join(parts)


def build_mixed():
    pos = f"{aspect()} {clause(POS_CLAUSE)}"
    neg = f"{aspect()} {clause(NEG_CLAUSE)}"
    connector = random.choice(["but", "but", "aana", "however", ",", "though"])
    body = f"{pos} {connector} {neg}" if random.random() < 0.5 else f"{neg} {connector} {pos}"
    if random.random() < 0.25:
        body = f"{clause(FILLER)}, {body}"
    if random.random() < 0.15:           # weak contrast — genuinely hard
        body = f"{pos} {connector} {clause(NEU_CLAUSE)}"
    return body


def elongate(text):
    words = text.split()
    if not words:
        return text
    i = random.randrange(len(words))
    if len(words[i]) > 3 and words[i][-1].isalpha():
        words[i] = words[i] + words[i][-1] * random.randint(2, 4)
    return " ".join(words)


def decorate(text, label):
    r = random.random()
    if label == "Positive":
        if r < 0.32:
            text = elongate(text)
        if r < 0.38:
            text += random.choice([" 😍", " 🔥🔥", " 😍😍😍", "!!!", "!!", " 👏"])
    elif label == "Negative":
        if r < 0.32:
            text = elongate(text)
        if r < 0.34:
            text += random.choice([" 😡", " 👎", " 😤", "!!!", "??", " 💔"])
        if r < 0.10:
            text = text.upper()
    elif label == "Mixed":
        if r < 0.16:
            text = elongate(text)
        if r < 0.10:
            text += random.choice(["!!", " 🙂"])
    else:
        if r < 0.08:
            text += "?"
    return text


BUILDERS = {
    "Positive": build_positive,
    "Negative": build_negative,
    "Neutral":  build_neutral,
    "Mixed":    build_mixed,
}


def make_rows(n_total=2400, noise_rate=0.07):
    plan = {"Positive": 0.44, "Negative": 0.24, "Neutral": 0.18, "Mixed": 0.14}
    rows = []
    for label, frac in plan.items():
        for _ in range(int(n_total * frac)):
            rows.append({"text": decorate(BUILDERS[label](), label), "label": label})

    # Annotation noise — real crowd-labelled corpora have it
    for r in random.sample(rows, int(len(rows) * noise_rate)):
        r["label"] = random.choice([c for c in plan if c != r["label"]])

    random.shuffle(rows)
    return rows


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = make_rows()
    with OUT.open("w", newline="", encoding="utf-8") as f:
        wri = csv.DictWriter(f, fieldnames=["text", "label"])
        wri.writeheader()
        wri.writerows(rows)

    from collections import Counter
    dist = Counter(r["label"] for r in rows)
    print(f"Wrote {len(rows)} rows -> {OUT}")
    for k, v in dist.most_common():
        print(f"  {k:9s} {v:5d}  ({v/len(rows):.1%})")
    print("\nSamples:")
    for r in rows[:6]:
        print(f"  [{r['label']:8s}] {r['text']}")
