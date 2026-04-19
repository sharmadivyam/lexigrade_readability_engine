"""
app.py
──────
LexiGrade — Flask Entry Point

Pipeline:
  Input Text → Preprocess → Embed → [ML Predict + Rule Metrics] → Fuse → JSON
"""

from flask import Flask, render_template, request, jsonify
import traceback

from utils.preprocessor import preprocess
from utils.embedder import get_embedding
from utils.predictor import predict_difficulty
from utils.analyzer import compute_metrics
from utils.fusion import fuse

app = Flask(__name__)


# ──────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.get_json(silent=True) or {}
    text = data.get("text", "").strip()

    if not text:
        return jsonify({"error": "No text provided."}), 400

    if len(text.split()) < 5:
        return jsonify({"error": "Please enter at least 5 words."}), 400

    try:
        # Layer 1: Preprocess
        preprocessed = preprocess(text)

        # Layer 2: Embed
        embedding = get_embedding(preprocessed["cleaned"])

        # Layer 3B: Rule-based metrics
        metrics = compute_metrics(preprocessed)

        # Layer 3A: ML prediction (fixed indentation from old app.py)
        features = [
            metrics["avg_sentence_length"],
            metrics["avg_word_length"],
            metrics["avg_syllables_per_word"],
            metrics["num_polysyllables"],
            metrics["ttr"],
        ]
        ml_result = predict_difficulty(embedding, features)

        # Layer 4: Fuse
        fused = fuse(ml_result, metrics)

        # Layer 5: Respond
        return jsonify(_build_response(ml_result, metrics, fused))

    except Exception:
        traceback.print_exc()
        return jsonify({"error": "Analysis failed. Check server logs."}), 500


# ──────────────────────────────────────────────
# Response builder
# ──────────────────────────────────────────────

def _build_response(ml_result: dict, metrics: dict, fused: dict) -> dict:
    return {
        # Primary output
        "difficulty_score": fused["final_score"],
        "difficulty_label": fused["final_label"],
        "difficulty_color": fused["difficulty_color"],
        "fusion_method":    fused["fusion_method"],

        # ML layer
        "ml_score":  ml_result["ml_score"],
        "ml_label":  ml_result["ml_label"],
        "ml_source": ml_result["source"],

        # Component scores (for breakdown chart)
        "component_scores": fused["component_scores"],

        # Readability formulas
        "fre":          metrics["fre"],
        "fre_pct":      metrics["fre_pct"],
        "fkg":          metrics["fkg"],
        "fog":          metrics["fog"],
        "smog":         metrics["smog"],
        "coleman_liau": metrics["coleman_liau"],
        "ari":          metrics["ari"],

        # Text statistics
        "num_words":              metrics["num_words"],
        "num_sentences":          metrics["num_sentences"],
        "avg_sentence_length":    metrics["avg_sentence_length"],
        "avg_word_length":        metrics["avg_word_length"],
        "avg_syllables_per_word": metrics["avg_syllables_per_word"],
        "num_polysyllables":      metrics["num_polysyllables"],
        "ttr":                    metrics["ttr"],

        # Suggestions
        "suggestions": metrics["suggestions"],
    }


# ──────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────

if __name__ == "__main__":
    print("\n  LexiGrade — Readability Analysis")
    print("  http://127.0.0.1:5000\n")
    app.run(debug=True)