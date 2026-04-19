"""
utils/fusion.py
───────────────
Layer 4 — Feature Fusion

Combines ML difficulty score + rule-based metrics into a
single calibrated final score (0–100) and label.

Rescue/override logic (in order of application)
────────────────────────────────────────────────
  1. Weighted blend of ML + normalised rule metrics
  2. Grade rescue (floor): FKG+FOG both high → enforce minimum score
     Floor is 75 (mid-Advanced), not 80, to avoid overshooting into Expert
  3. ML trust override: if ML clearly says Expert (≥75) with any
     meaningful confidence (≥0.03), trust it over weak rule signals

Boundaries: unified at 20 / 40 / 60 / 80 throughout.
"""

import os
import numpy as np

FUSION_MODEL_PATH = os.path.join(
    os.path.dirname(__file__), "..", "model", "fusion_model.pkl"
)

_fusion_model = None


# ──────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────

def fuse(ml_result: dict, metrics: dict) -> dict:
    model = _load_fusion_model()
    if model is not None:
        return _model_fusion(model, ml_result, metrics)
    return _weighted_fusion(ml_result, metrics)


# ──────────────────────────────────────────────
# Weights  (must sum to 1.0)
# ──────────────────────────────────────────────

WEIGHTS = {
    "ml_score": 0.55,
    "fre":      0.15,
    "fkg":      0.13,
    "fog":      0.09,
    "smog":     0.04,
    "cli":      0.02,
    "ari":      0.02,
}


def _weighted_fusion(ml_result: dict, metrics: dict) -> dict:
    ml_score   = ml_result["ml_score"]
    confidence = ml_result.get("confidence", 0.0)

    # ── Normalise rule metrics to 0-100 difficulty ──
    fre_diff  = _normalise(100 - metrics["fre"],    lo=-50, hi=220)
    fkg_diff  = _normalise(metrics["fkg"],          lo=0,   hi=25)
    fog_diff  = _normalise(metrics["fog"],          lo=0,   hi=25)
    smog_diff = _normalise(metrics["smog"],         lo=0,   hi=25)
    cli_diff  = _normalise(metrics["coleman_liau"], lo=0,   hi=25)
    ari_diff  = _normalise(metrics["ari"],          lo=0,   hi=25)

    component_scores = {
        "ml_score":  round(ml_score,  2),
        "fre_diff":  round(fre_diff,  2),
        "fkg_diff":  round(fkg_diff,  2),
        "fog_diff":  round(fog_diff,  2),
        "smog_diff": round(smog_diff, 2),
        "cli_diff":  round(cli_diff,  2),
        "ari_diff":  round(ari_diff,  2),
    }

    # ── ML confidence boost ─────────────────────
    # High-confidence ML predictions get extra weight.
    ml_boost    = min(confidence * 0.3, 0.15)
    rule_shrink = ml_boost / 6

    final_score = (
        (WEIGHTS["ml_score"] + ml_boost)            * ml_score  +
        (WEIGHTS["fre"]      - rule_shrink)          * fre_diff  +
        (WEIGHTS["fkg"]      - rule_shrink)          * fkg_diff  +
        (WEIGHTS["fog"]      - rule_shrink)          * fog_diff  +
        (WEIGHTS["smog"]     - rule_shrink)          * smog_diff +
        (WEIGHTS["cli"]      - rule_shrink)          * cli_diff  +
        (WEIGHTS["ari"]      - rule_shrink)          * ari_diff
    )
    final_score = float(np.clip(final_score, 0, 100))

    fkg = metrics["fkg"]
    fog = metrics["fog"]
    rescue_applied = None

    # ── Grade rescue (floor) ────────────────────
    # When both FKG and FOG independently signal very high grade level,
    # enforce a minimum score so the ML can't underpredict hard text.
    #
    # Floor is 75 (solid Advanced), NOT 80 (Expert boundary).
    # This ensures texts like "epistemological underpinnings" (FKG=22)
    # land in Advanced rather than being falsely promoted to Expert.
    # Only genuine Expert signals (ML ≥ 75) can cross 80.
    if fkg >= 18 and fog >= 18 and final_score < 75:
        final_score = 75.0
        rescue_applied = "floor:75 (FKG+FOG≥18)"

    elif fkg >= 14 and fog >= 14 and final_score < 60:
        final_score = 60.0
        rescue_applied = "floor:60 (FKG+FOG≥14)"

    # ── ML trust override ────────────────────────
    # If the ML score itself is above the Expert boundary (≥ 80), trust it
    # even when rule signals drag the weighted blend below 80.
    # This handles short Expert sentences where FRE is misleadingly high.
    #
    # IMPORTANT: threshold is ml_score ≥ 80, NOT ≥ 75.
    # A raw ML score of 77 is inside the Advanced band — we must not
    # manufacture an Expert label from that. Only override when ML itself
    # is unambiguously calling Expert.
    if ml_score >= 80 and confidence >= 0.03 and final_score < 80:
        final_score = max(final_score, min(ml_score, 100))
        rescue_applied = (rescue_applied or "") + " ml_trust_override"

    final_score = round(float(np.clip(final_score, 0, 100)), 2)
    final_label = _score_to_label(final_score)

    if rescue_applied:
        component_scores["rescue"] = rescue_applied.strip()

    return {
        "final_score":      final_score,
        "final_label":      final_label,
        "difficulty_color": LABEL_COLORS[final_label],
        "fusion_method":    "weighted",
        "component_scores": component_scores,
    }


# ──────────────────────────────────────────────
# Strategy 2 — Model Fusion  (optional)
# ──────────────────────────────────────────────

def _model_fusion(model, ml_result: dict, metrics: dict) -> dict:
    feature_vector = np.array([[
        ml_result["ml_score"],
        metrics["fre"],
        metrics["fkg"],
        metrics["fog"],
        metrics["smog"],
        metrics["coleman_liau"],
        metrics["ari"],
    ]])

    final_score = float(np.clip(model.predict(feature_vector)[0], 0, 100))
    final_label = _score_to_label(final_score)

    return {
        "final_score":      round(final_score, 2),
        "final_label":      final_label,
        "difficulty_color": LABEL_COLORS[final_label],
        "fusion_method":    "model",
        "component_scores": {"ml_score": ml_result["ml_score"]},
    }


# ──────────────────────────────────────────────
# Label / colour — unified boundaries
# ──────────────────────────────────────────────

SCORE_BANDS = [
    (0,  20,  "Beginner"),
    (20, 40,  "Elementary"),
    (40, 60,  "Intermediate"),
    (60, 80,  "Advanced"),
    (80, 101, "Expert"),
]

LABEL_COLORS = {
    "Beginner":     "#22c55e",
    "Elementary":   "#84cc16",
    "Intermediate": "#f59e0b",
    "Advanced":     "#f97316",
    "Expert":       "#ef4444",
}


def _score_to_label(score: float) -> str:
    for lo, hi, label in SCORE_BANDS:
        if lo <= score < hi:
            return label
    return "Expert"


def _normalise(value: float, lo: float, hi: float) -> float:
    return float(np.clip((value - lo) / (hi - lo) * 100, 0, 100))


# ──────────────────────────────────────────────
# Fusion model loader
# ──────────────────────────────────────────────

def _load_fusion_model():
    global _fusion_model
    if _fusion_model is None:
        path = os.path.abspath(FUSION_MODEL_PATH)
        if os.path.exists(path):
            import joblib
            _fusion_model = joblib.load(path)
        else:
            _fusion_model = False
    return _fusion_model if _fusion_model is not False else None