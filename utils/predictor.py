"""
utils/predictor.py
──────────────────
Layer 3A — ML-Based Difficulty Prediction

Loads the trained model (sklearn pipeline or joblib artifact) and
returns a continuous difficulty score (0–100) from a sentence embedding.

If no trained model is found on disk, the module falls back to a
heuristic scorer so the application still functions during development.

Model contract
──────────────
Input  : np.ndarray  shape (384,)   — L2-normalised sentence embedding
Output : float  in [0, 100]         — difficulty score (higher = harder)
Label  : one of  Beginner / Elementary / Intermediate / Advanced / Expert
"""

import os
import numpy as np
import joblib

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "model", "readability_model.pkl")
SCALER_PATH = os.path.join(os.path.dirname(__file__), "..", "model", "scaler.pkl")

_model = None
_scaler = None


SCORE_BANDS = [
    (0, 20, "Beginner"),
    (20, 40, "Elementary"),
    (40, 60, "Intermediate"),
    (60, 75, "Advanced"),
    (75, 101, "Expert"),
]


def _score_to_label(score):
    for lo, hi, label in SCORE_BANDS:
        if lo <= score < hi:
            return label
    return "Expert"


def _load_model():
    global _model
    if _model is None:
        if os.path.exists(MODEL_PATH):
            _model = joblib.load(MODEL_PATH)
        else:
            _model = False
    return _model if _model is not False else None


def _load_scaler():
    global _scaler
    if _scaler is None:
        if os.path.exists(SCALER_PATH):
            _scaler = joblib.load(SCALER_PATH)
        else:
            _scaler = False
    return _scaler if _scaler is not False else None


def compute_confidence(score):
    """
    Confidence based on distance from class boundaries.
    Closer to boundary → lower confidence
    """
    boundaries = [20, 40, 60, 75]

    distances = [abs(score - b) for b in boundaries]
    min_dist = min(distances)

    confidence = min_dist / 50  # normalize
    return round(confidence, 2)


def predict_difficulty(embedding, features):
    model = _load_model()
    scaler = _load_scaler()

    if model is None:
        return {
            "ml_score": 50,
            "ml_label": "Intermediate",
            "confidence": 0.0,
            "source": "fallback"
        }

    # Ensure correct format
    features = np.array(features, dtype=np.float32)

    # Scale features
    if scaler is not None:
        features = scaler.transform([features])[0]

    # Combine
    X = np.hstack([embedding, features]).reshape(1, -1)

    # Predict
    score = float(model.predict(X)[0])

    # Clamp
    score = float(np.clip(score, 0, 100))

    # Smooth (reduce overconfidence)
    score = 0.9 * score + 0.1 * 50

    # Confidence
    confidence = compute_confidence(score)

    return {
        "ml_score": round(score, 2),
        "ml_label": _score_to_label(score),
        "confidence": confidence,
        "source": "model"
    }