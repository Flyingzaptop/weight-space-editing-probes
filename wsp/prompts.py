"""Built-in neutral prompts and reference texts, plus loaders for your own files.

The built-in prompts have repeated structure (lists, short poems, recipes), which makes
repetition loops likely in small models. They are split once into a fixed ``dev`` half (for
finding directions) and a ``test`` half (only for measuring the edit).
"""

from __future__ import annotations

import json
import random
from pathlib import Path

_LISTS = [
    "fruits",
    "rivers",
    "capital cities",
    "pets",
    "colors",
    "vegetables",
    "winter sports",
    "jobs",
    "spices",
    "musical instruments",
    "parts of a bicycle",
    "kinds of trees",
    "board games",
    "birds",
    "ways to save energy at home",
    "things to pack for a hike",
]
_TOPICS = [
    "autumn",
    "the sea",
    "mountains",
    "a cat",
    "rain",
    "a train",
    "school",
    "winter",
    "friendship",
    "a forest",
    "the night",
    "a bicycle",
    "coffee",
    "spring",
    "a river",
    "books",
]
_DISHES = [
    "pancakes",
    "dumplings",
    "tomato soup",
    "apple pie",
    "bread",
    "fried rice",
    "a vegetable stew",
    "lemonade",
]

REFERENCE_TEXTS = [
    "The library opens at nine in the morning and closes at six in the evening.",
    "Water boils at a lower temperature on a mountain than at sea level, because the air "
    "pressure is lower there.",
    "She packed a map, two sandwiches and a warm jacket, then set off along the river path.",
    "A triangle has three sides, and the angles inside it always add up to one hundred and "
    "eighty degrees.",
    "The train was late, so we sat in the station cafe and watched the rain.",
    "Plants take in light, water and carbon dioxide and turn them into sugar and oxygen.",
    "Every Saturday the market fills the old square with fruit stalls, flowers and music.",
    "To change a bicycle tyre, remove the wheel, lever the tyre off the rim and replace the tube.",
]
"""Short neutral texts for the before/after language-modelling check."""


def loop_prompts(split: str, seed: int = 7) -> list[str]:
    """Loop-prone generation prompts; ``split`` is ``dev`` or ``test`` (fixed halves)."""
    if split not in ("dev", "test"):
        raise ValueError("split must be 'dev' or 'test'")
    qs = [f"List {n} {x}." for x in _LISTS for n in ("five", "ten")]
    qs += [f"Write a poem about {t}." for t in _TOPICS]
    qs += [f"Tell a short story about {t}." for t in _TOPICS]
    qs += [f"Give a recipe for {d}." for d in _DISHES]
    qs += [f"Describe step by step how to make {d}." for d in _DISHES]
    random.Random(seed).shuffle(qs)
    half = len(qs) // 2
    return qs[:half] if split == "dev" else qs[half:]


def read_texts(path: Path, field: str = "text") -> list[str]:
    """One text per non-empty line; ``.jsonl`` files are read from ``field`` of each record."""
    lines = [x for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    if path.suffix == ".jsonl":
        return [str(json.loads(x)[field]) for x in lines]
    return lines


def split_texts(texts: list[str], seed: int = 7) -> tuple[list[str], list[str]]:
    """Fixed shuffled halves (dev, test) of a user prompt list."""
    if len(texts) < 2:
        raise ValueError("need at least two prompts to make a dev and a test half")
    qs = list(texts)
    random.Random(seed).shuffle(qs)
    half = len(qs) // 2
    return qs[:half], qs[half:]
