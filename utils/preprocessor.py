"""
utils/preprocessor.py
─────────────────────
Layer 1 — Preprocessing

Responsibilities:
  • Sentence segmentation
  • Tokenization
  • Lowercasing + basic cleaning

Returns a normalised dict that every downstream layer can consume.
"""

import re
from typing import List


# ──────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────

def preprocess(text: str) -> dict:
    """
    Clean and segment raw input text.

    Returns
    -------
    {
        "original"  : str          – untouched input
        "cleaned"   : str          – cleaned version (for embeddings / metrics)
        "sentences" : List[str]    – individual sentences
        "tokens"    : List[str]    – lowercase word tokens
        "num_words" : int
        "num_sentences": int
    }
    """
    original = text

    # 1. Normalise whitespace and remove control characters
    cleaned = re.sub(r"[\r\n\t]+", " ", text)
    cleaned = re.sub(r" {2,}", " ", cleaned).strip()

    # 2. Sentence segmentation  (simple but robust)
    sentences = _segment_sentences(cleaned)

    # 3. Tokenise  (keep only alphabetic tokens + contractions)
    tokens = _tokenize(cleaned)

    return {
        "original":      original,
        "cleaned":       cleaned,
        "sentences":     sentences,
        "tokens":        tokens,
        "num_words":     len(tokens),
        "num_sentences": max(len(sentences), 1),
    }


# ──────────────────────────────────────────────
# Internal helpers
# ──────────────────────────────────────────────

def _segment_sentences(text: str) -> List[str]:
    """Split on sentence-ending punctuation while keeping abbreviations intact."""
    # Replace known abbreviation periods with a placeholder so they don't trigger splits
    abbrev_pattern = r"\b(Mr|Mrs|Ms|Dr|Prof|Sr|Jr|vs|etc|i\.e|e\.g)\."
    protected = re.sub(abbrev_pattern, r"\1<DOT>", text, flags=re.IGNORECASE)

    # Split on [.!?] followed by whitespace (fixed-width lookbehind is fine here)
    parts = re.split(r"(?<=[.!?])\s+", protected)

    # Restore placeholders and return non-empty sentences
    return [s.replace("<DOT>", ".").strip() for s in parts if s.strip()]


def _tokenize(text: str) -> List[str]:
    """Lowercase alphabetic tokens only (no punctuation, no digits)."""
    return re.findall(r"[a-zA-Z']+", text.lower())