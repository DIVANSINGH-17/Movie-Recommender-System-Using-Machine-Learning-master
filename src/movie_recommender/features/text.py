"""Text normalisation shared by indexing and search."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from functools import lru_cache

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
_NON_ALPHANUMERIC = re.compile(r"[^a-z0-9]+")
_LEADING_ARTICLE = re.compile(r"^(?:the|a|an)\s+")

# Frequent in plot summaries of every genre, so they add noise rather than meaning.
SYNOPSIS_STOP_WORDS = frozenset(
    {"film", "films", "movie", "movies", "story", "stories", "tale", "based", "follows", "finds"}
)
STOP_WORDS = frozenset(ENGLISH_STOP_WORDS) | SYNOPSIS_STOP_WORDS

_stemmer = PorterStemmer()


def fold(text: str) -> str:
    """Lowercase and strip accents, so "Amélie" and "amelie" compare equal."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).casefold()


def words(text: str) -> list[str]:
    return _WORD.findall(fold(text))


@lru_cache(maxsize=100_000)
def stem(word: str) -> str:
    """Porter stem; cached because a small vocabulary accounts for most occurrences."""
    return _stemmer.stem(word)


def content_words(text: str, stemmed: bool = True) -> list[str]:
    """Words that carry meaning, optionally reduced to stems."""
    kept = (word.removesuffix("'s") for word in words(text) if word not in STOP_WORDS)
    kept = (word for word in kept if len(word) > 1)
    return [stem(word) for word in kept] if stemmed else list(kept)


def entity_token(name: str, prefix: str = "") -> str:
    """Collapse a multi-word name to one token, e.g. "Sam Mendes" to "sammendes".

    Without this, "Sam Mendes" and "Sam Worthington" would look related through "sam". The
    optional prefix keeps, say, a keyword from colliding with a person of the same name.
    """
    token = _NON_ALPHANUMERIC.sub("", fold(name))
    return f"{prefix}{token}" if token else ""


def entity_tokens(names: Iterable[str], prefix: str = "") -> list[str]:
    return [token for name in names if (token := entity_token(name, prefix))]


def title_key(title: str) -> str:
    """Comparison form of a title: folded, unpunctuated and without a leading article."""
    spaced = _NON_ALPHANUMERIC.sub(" ", fold(title).replace("&", " and ").replace("'", ""))
    collapsed = " ".join(spaced.split())
    return _LEADING_ARTICLE.sub("", collapsed) or collapsed
