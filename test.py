"""
test.py
───────
LexiGrade — End-to-End Pipeline Test

Runs the full hybrid pipeline on a set of hand-crafted samples
spanning all 5 difficulty levels.

Usage
─────
    python test.py

No trained model is required — the predictor will fall back to
the heuristic scorer if model/readability_model.pkl is absent.
"""

import textwrap

from utils.preprocessor import preprocess
from utils.analyzer import compute_metrics
from utils.embedder import get_embedding
from utils.predictor import predict_difficulty
from utils.fusion import fuse


TEST_CASES = [
    (
        "The cat sat on the mat. She is happy. The sun is bright today.",
        "Beginner"
    ),
    (
        "Students should read every day to improve their vocabulary. Reading helps the brain grow stronger.",
        "Elementary"
    ),
    (
        "Effective time management requires balancing multiple responsibilities while maintaining focus on long-term goals.",
        "Intermediate"
    ),
    (
        "The epistemological underpinnings of contemporary cognitive science suggest that perception is inherently constructive.",
        "Advanced"
    ),
    (
        "Stochastic gradient descent convergence in non-convex loss landscapes is contingent upon learning rate annealing strategies.",
        "Expert"
    )
]


def run_pipeline(text: str) -> dict:
    # Step 1: preprocess
    preprocessed = preprocess(text)

    # Step 2: embedding
    embedding = get_embedding(preprocessed["cleaned"])

    # Step 3: metrics
    metrics = compute_metrics(preprocessed)

    # Step 4: features
    features = [
        metrics["avg_sentence_length"],
        metrics["avg_word_length"],
        metrics["avg_syllables_per_word"],
        metrics["num_polysyllables"],
        metrics["ttr"]
    ]

    # Step 5: ML prediction
    ml_result = predict_difficulty(embedding, features)

    # Step 6: fusion
    fused = fuse(ml_result, metrics)

    return {
        "ml_score": ml_result["ml_score"],
        "ml_label": ml_result["ml_label"],
        "confidence": ml_result["confidence"],
        "ml_source": ml_result["source"],
        "fre": metrics["fre"],
        "fkg": metrics["fkg"],
        "final_score": fused["final_score"],
        "final_label": fused["final_label"],
        "fusion_method": fused["fusion_method"],
        "num_words": metrics["num_words"],
    }


def main():
    print("=" * 70)
    print("  LexiGrade — Pipeline Test (Final Version)")
    print("=" * 70)

    for text, expected in TEST_CASES:
        result = run_pipeline(text)

        status = "✓" if result["final_label"] == expected else "✗"

        print(f"\n[{status}] Expected: {expected:>12}  →  Got: {result['final_label']:>12}  (score: {result['final_score']:5.1f})")

        print(
            f"    ML: {result['ml_label']:>12}  "
            f"score={result['ml_score']:5.1f}  "
            f"conf={result['confidence']:.2f}  "
            f"source={result['ml_source']}"
        )

        print(
            f"    FRE={result['fre']:6.1f}  "
            f"FKG={result['fkg']:5.1f}  "
            f"fusion={result['fusion_method']}"
        )

        print(f"    Words={result['num_words']}")

        wrapped_text = textwrap.shorten(text, width=80, placeholder="…")
        print(f'    Text: "{wrapped_text}"')

    print("\n" + "=" * 70)
    print("  Test complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()