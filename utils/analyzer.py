"""
utils/analyzer.py
─────────────────
Layer 3B — Rule-Based Readability Metrics

Computes 6 industry-standard formulas from preprocessed text.
All functions are pure and stateless — they operate on the
preprocessed dict produced by preprocessor.preprocess().

Formulas implemented
────────────────────
  FRE   – Flesch Reading Ease          (0–100, higher = easier)
  FKG   – Flesch-Kincaid Grade Level
  FOG   – Gunning Fog Index
  SMOG  – SMOG Index
  CLI   – Coleman-Liau Index
  ARI   – Automated Readability Index
"""

import re
import math
from typing import List


# ──────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────

def compute_metrics(preprocessed: dict) -> dict:
    """
    Parameters
    ----------
    preprocessed : output of preprocessor.preprocess()

    Returns
    -------
    dict with all linguistic metrics + suggestions list.
    """
    tokens    = preprocessed["tokens"]
    sentences = preprocessed["sentences"]
    cleaned   = preprocessed["cleaned"]

    num_words     = max(preprocessed["num_words"], 1)
    num_sentences = max(preprocessed["num_sentences"], 1)
    num_chars     = len(re.sub(r"\s", "", cleaned))  # chars excluding spaces

    # Syllable counts
    syllable_counts   = [_count_syllables(w) for w in tokens]
    num_syllables     = sum(syllable_counts)
    num_polysyllables = sum(1 for c in syllable_counts if c >= 3)

    avg_sentence_length   = num_words / num_sentences
    avg_syllables_per_word = num_syllables / num_words
    avg_word_length        = num_chars / num_words

    # ── Formulas ──────────────────────────────
    fre  = _flesch_reading_ease(avg_sentence_length, avg_syllables_per_word)
    fkg  = _flesch_kincaid_grade(avg_sentence_length, avg_syllables_per_word)
    fog  = _gunning_fog(avg_sentence_length, num_polysyllables, num_words)
    smog = _smog(num_polysyllables, num_sentences)
    cli  = _coleman_liau(num_chars, num_words, num_sentences)
    ari  = _automated_readability(num_chars, num_words, num_sentences)

    # ── Vocabulary diversity ───────────────────
    unique_tokens = set(tokens)
    ttr = len(unique_tokens) / num_words if num_words else 0

    # ── Suggestions ───────────────────────────
    suggestions = _generate_suggestions(
        fre=fre,
        avg_sentence_length=avg_sentence_length,
        avg_syllables_per_word=avg_syllables_per_word,
        ttr=ttr,
    )

    return {
        # Core counts
        "num_words":     num_words,
        "num_sentences": num_sentences,

        # Derived averages
        "avg_sentence_length":    round(avg_sentence_length, 2),
        "avg_word_length":        round(avg_word_length, 2),
        "avg_syllables_per_word": round(avg_syllables_per_word, 2),
        "num_polysyllables":      num_polysyllables,
        "ttr":                    round(ttr, 3),

        # Readability scores
        "fre":          round(fre, 2),
        "fre_pct":      round(min(max(fre, 0), 100), 2),
        "fkg":          round(fkg, 2),
        "fog":          round(fog, 2),
        "smog":         round(smog, 2),
        "coleman_liau": round(cli, 2),
        "ari":          round(ari, 2),

        # Improvement suggestions
        "suggestions": suggestions,
    }


# ──────────────────────────────────────────────
# Readability formulas
# ──────────────────────────────────────────────

def _flesch_reading_ease(asl: float, asw: float) -> float:
    """206.835 − 1.015·ASL − 84.6·ASW"""
    return 206.835 - (1.015 * asl) - (84.6 * asw)


def _flesch_kincaid_grade(asl: float, asw: float) -> float:
    """0.39·ASL + 11.8·ASW − 15.59"""
    return (0.39 * asl) + (11.8 * asw) - 15.59


def _gunning_fog(asl: float, poly: int, words: int) -> float:
    """0.4 · (ASL + 100 · poly/words)"""
    return 0.4 * (asl + 100 * (poly / words))


def _smog(poly: int, sentences: int) -> float:
    """3 + √(poly · 30/sentences)"""
    if sentences < 3:
        return 0.0
    return 3 + math.sqrt(poly * (30 / sentences))


def _coleman_liau(chars: int, words: int, sentences: int) -> float:
    """0.0588·L − 0.296·S − 15.8  (L=chars/100words, S=sentences/100words)"""
    L = (chars / words) * 100
    S = (sentences / words) * 100
    return 0.0588 * L - 0.296 * S - 15.8


def _automated_readability(chars: int, words: int, sentences: int) -> float:
    """4.71·(chars/words) + 0.5·(words/sentences) − 21.43"""
    return 4.71 * (chars / words) + 0.5 * (words / sentences) - 21.43


# ──────────────────────────────────────────────
# Syllable counter  (hand-crafted rules, no NLTK)
# ──────────────────────────────────────────────

def _count_syllables(word: str) -> int:
    word = word.lower().strip("'")
    if len(word) <= 3:
        return 1

    # Remove silent trailing 'e'
    word = re.sub(r"e$", "", word)

    # Count vowel groups
    vowel_groups = re.findall(r"[aeiouy]+", word)
    count = len(vowel_groups)

    return max(count, 1)


# ──────────────────────────────────────────────
# Improvement suggestions
# ──────────────────────────────────────────────

def _generate_suggestions(
    fre: float,
    avg_sentence_length: float,
    avg_syllables_per_word: float,
    ttr: float,
) -> List[str]:
    tips = []

    if avg_sentence_length > 20:
        tips.append(
            f"Your average sentence length is {avg_sentence_length:.0f} words — "
            "try breaking longer sentences into two shorter ones."
        )

    if avg_syllables_per_word > 2.0:
        tips.append(
            "Many words have 3+ syllables. Consider replacing complex words "
            "with simpler equivalents where possible."
        )

    if fre < 30:
        tips.append(
            "Flesch Reading Ease is very low (< 30). The text may be difficult "
            "for a general audience — simplify vocabulary or sentence structure."
        )
    elif fre > 80:
        tips.append(
            "Flesch Reading Ease is high (> 80). The text is very accessible "
            "— suitable for a wide audience."
        )

    if ttr < 0.4:
        tips.append(
            "Low vocabulary diversity detected. Consider varying word choice "
            "to make the text more engaging."
        )

    if not tips:
        tips.append(
            "Text structure looks well-balanced. No major readability issues found."
        )

    return tips
