"""
train.py
────────
LexiGrade — Hybrid Training  (Embeddings + Linguistic Features)

Fixes vs previous version:
  - Class balancing via sample_weight (no data is thrown away)
  - Stratified split — every class guaranteed in test set
  - Per-class MAE breakdown for proper diagnostics
  - Feature name fix (no more sklearn warning)
  - zero_division=0 suppresses precision warnings

Usage
─────
    python train.py
    python train.py --data data/readability_fixed.csv
"""

import os
import argparse
import numpy as np
import pandas as pd
import joblib
from collections import Counter
from lightgbm import LGBMRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from utils.preprocessor import preprocess
from utils.analyzer import compute_metrics
from utils.embedder import get_model


DATA_PATH   = "data/readability_fixed.csv"
MODEL_DIR   = "model"
MODEL_PATH  = os.path.join(MODEL_DIR, "readability_model.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")

LABEL_TO_SCORE = {
    "Beginner":     10,
    "Elementary":   30,
    "Intermediate": 50,
    "Advanced":     65,
    "Expert":       85,
}

SCORE_BANDS = [
    (0, 20, "Beginner"),
    (20, 40, "Elementary"),
    (40, 60, "Intermediate"),
    (60, 75, "Advanced"),
    (75, 101, "Expert"),
]

LABEL_ORDER = ["Beginner", "Elementary", "Intermediate", "Advanced", "Expert"]
FEATURE_NAMES = ["avg_sent_len", "avg_word_len", "avg_syl_per_word", "polysyllables", "ttr"]


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def score_to_label(score: float) -> str:
    for lo, hi, label in SCORE_BANDS:
        if lo <= score < hi:
            return label
    return "Expert"


def extract_features(texts: list) -> np.ndarray:
    rows = []
    for text in texts:
        pre = preprocess(text)
        m = compute_metrics(pre)
        rows.append([
            m["avg_sentence_length"],
            m["avg_word_length"],
            m["avg_syllables_per_word"],
            m["num_polysyllables"],
            m["ttr"],
        ])
    return np.array(rows, dtype=np.float32)


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

def main(data_path: str):
    print("=" * 60)
    print("  LexiGrade — Hybrid Training")
    print("=" * 60)

    # ── Load ──────────────────────────────────
    df = pd.read_csv(data_path).dropna(subset=["text", "label"])
    df = df[df["label"].isin(LABEL_TO_SCORE.keys())].reset_index(drop=True)

    print(f"\nLoaded {len(df)} samples")
    print("\nLabel distribution:")
    dist = Counter(df["label"])
    for lbl in LABEL_ORDER:
        cnt = dist.get(lbl, 0)
        pct = cnt / len(df) * 100
        bar = "█" * (cnt // 10)
        print(f"  {lbl:14} {cnt:4}  ({pct:4.1f}%)  {bar}")

    # ── Scores ────────────────────────────────
    if "score" in df.columns:
        y = df["score"].values.astype(float)
        print("\nUsing 'score' column as regression target.")
    else:
        y = df["label"].map(LABEL_TO_SCORE).values.astype(float)
        print("\nNo 'score' column — mapping from labels.")

    labels = df["label"].tolist()
    texts  = df["text"].tolist()

    # ── Embeddings ────────────────────────────
    print("\nEncoding embeddings...")
    encoder = get_model()
    embeddings = encoder.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype(np.float32)

    # ── Linguistic features ───────────────────
    print("Extracting linguistic features...")
    features_raw = extract_features(texts)

    # ── Scale features ────────────────────────
    # Fit on a named DataFrame so the scaler stores column names.
    # predictor.py passes a DataFrame with the same names, which eliminates
    # the "X has feature names but StandardScaler was fitted without" warning.
    scaler = StandardScaler()
    features_df = pd.DataFrame(features_raw, columns=FEATURE_NAMES)
    features_scaled = scaler.fit_transform(features_df)
    joblib.dump(scaler, SCALER_PATH)
    print(f"Scaler saved → {SCALER_PATH}")

    # ── Combine ───────────────────────────────
    all_feat_names = [f"emb_{i}" for i in range(embeddings.shape[1])] + FEATURE_NAMES
    X = np.hstack([embeddings, features_scaled])
    print(f"Feature matrix: {X.shape}")

    # ── Stratified train/test split ───────────
    # stratify ensures every class appears proportionally in the test set
    X_train, X_test, y_train, y_test, lbl_train, lbl_test = train_test_split(
        X, y, labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )

    # ── Sample weights (handle imbalance) ─────
    # Upweights minority classes (Advanced, Expert) so the model
    # doesn't just predict the majority (Beginner) for everything.
    sample_weights = compute_sample_weight("balanced", lbl_train)

    # Extra boost for Expert — balanced alone isn't enough given only ~10% share.
    # Multiplying Expert weights by 2.5 strongly incentivises correct Expert splits.
    sample_weights = np.array([
        w * 2.5 if lbl == "Expert" else w
        for w, lbl in zip(sample_weights, lbl_train)
    ])

    print("\nEffective sample weights per class:")
    seen = {}
    for lbl, w in zip(lbl_train, sample_weights):
        seen[lbl] = round(w, 3)
    for lbl in LABEL_ORDER:
        if lbl in seen:
            print(f"  {lbl:14}  {seen[lbl]}")

    # ── Train ─────────────────────────────────
    print("\nTraining LightGBM regressor...")
    model = LGBMRegressor(
        n_estimators=700,          # more trees → better minority-class boundary learning
        learning_rate=0.025,       # slightly lower to take advantage of extra trees
        max_depth=7,               # one extra level helps Expert edge cases
        num_leaves=40,
        min_child_samples=3,       # very low — lets Expert leaf get its own split
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.05,            # less L1 regularisation — Expert has fewer samples
        reg_lambda=0.1,
        random_state=42,
        verbose=-1,
    )

    model.fit(
        X_train, y_train,
        sample_weight=sample_weights,
        feature_name=all_feat_names,   # fixes the sklearn feature name warning
        eval_set=[(X_test, y_test)],
    )

    # ── Evaluate ──────────────────────────────
    y_pred = np.clip(model.predict(X_test), 0, 100)
    mae = mean_absolute_error(y_test, y_pred)
    print(f"\nOverall MAE: {mae:.2f}")

    # Per-class MAE — most useful diagnostic for imbalanced regression
    y_test_labels = [score_to_label(s) for s in y_test]
    y_pred_labels = [score_to_label(s) for s in y_pred]

    print("\nPer-class MAE:")
    for lbl in LABEL_ORDER:
        idxs = [i for i, l in enumerate(y_test_labels) if l == lbl]
        if not idxs:
            print(f"  {lbl:14}  — no test samples")
            continue
        class_mae = mean_absolute_error(
            [y_test[i] for i in idxs],
            [y_pred[i] for i in idxs],
        )
        print(f"  {lbl:14}  MAE={class_mae:.2f}  (n={len(idxs)})")

    # Classification report at label level
    print("\nClassification report (label-level):\n")
    print(classification_report(
        y_test_labels,
        y_pred_labels,
        labels=LABEL_ORDER,
        zero_division=0,   # suppresses precision warnings for empty classes
    ))

    # ── Save ──────────────────────────────────
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Model saved → {MODEL_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=DATA_PATH)
    args = parser.parse_args()
    main(args.data)