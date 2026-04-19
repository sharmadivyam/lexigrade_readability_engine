"""
utils/embedder.py
─────────────────
Layer 2 — Semantic Representation

Uses `sentence-transformers` (all-MiniLM-L6-v2) to encode text into
a dense 384-dimensional vector.

Why sentence-transformers instead of TF-IDF?
  ✓ Captures meaning, not just word frequency
  ✓ Handles synonyms and paraphrases robustly
  ✓ Generalises to unseen vocabulary
  ✓ Pre-trained on massive corpora — zero annotation needed

The model is lazy-loaded once and cached in memory for the
lifetime of the process (thread-safe after first call).
"""

import numpy as np
from typing import Union

_model = None          # module-level singleton


# ──────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────

def get_embedding(text: str) -> np.ndarray:
    """
    Encode a piece of text into a 384-d float32 vector.

    Parameters
    ----------
    text : str  – any length of raw/cleaned text

    Returns
    -------
    np.ndarray  shape (384,)
    """
    model = _load_model()
    embedding = model.encode(text, convert_to_numpy=True, normalize_embeddings=True)
    return embedding.astype(np.float32)


def get_model():
    """Expose the underlying SentenceTransformer (e.g. for batch encoding)."""
    return _load_model()


# ──────────────────────────────────────────────
# Internal helpers
# ──────────────────────────────────────────────

def _load_model():
    """Load model on first call, then return cached instance."""
    global _model
    if _model is None:
        try:
            from sentence_transformers import SentenceTransformer
            _model = SentenceTransformer("all-MiniLM-L6-v2")
        except ImportError:
            raise ImportError(
                "sentence-transformers is not installed. "
                "Run:  pip install sentence-transformers"
            )
    return _model
