"""Small text helpers: words, stems, sentences and token counts."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from functools import lru_cache

WORD = re.compile(r"[a-z0-9]+(?:[-.][a-z0-9]+)*")
STOPWORDS = frozenset(
    """a an and any are as at be been but by can could did do does for from get had has have how i
    if in into is it its me my of on or our out should so some than that the their them then there
    these they this to up us was we were what when where which who why will with would you your
    much many mean means""".split()
)
_SUFFIXES = ("ations", "ation", "ings", "ing", "ies", "ed", "es", "s", "e")


@lru_cache(maxsize=50_000)
def stem(word: str) -> str:
    """Crude suffix stripping, so that "refunds" and "refunded" meet. Codes are left alone."""
    if any(c.isdigit() for c in word):
        return word
    for suffix in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[: -len(suffix)]
            break
    return word[:-1] + "i" if word.endswith("y") and len(word) > 3 else word


def terms(text: str) -> list[str]:
    """Lowercase, split, drop stop words, stem. Keeps codes such as ts-4009 in one piece."""
    return [stem(w) for w in WORD.findall(text.lower()) if w not in STOPWORDS]


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9`\"'])|\n+")


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_END.split(text) if s and s.strip()]


def approx_tokens(text: str) -> int:
    """About 4 characters per token in English."""
    return max(1, (len(text) + 3) // 4) if text else 0


def token_counter(offline: bool) -> Callable[[str], int]:
    """The real tokenizer, or the estimate when its vocabulary can't be downloaded."""
    if offline:
        return approx_tokens
    try:
        import tiktoken

        encoding = tiktoken.get_encoding("cl100k_base")  # used by text-embedding-3-*
    except Exception:
        logging.getLogger("rag").warning("tiktoken vocabulary unavailable, estimating tokens")
        return approx_tokens
    return lambda text: len(encoding.encode(text, disallowed_special=()))
