# LexiGrade — Hybrid Readability Analysis Tool

> Combines **semantic ML** + **linguistic rules** for more reliable text difficulty prediction.

---

## 📁 Project Structure

```
lexigrade/
├── app.py                    ← Flask server + pipeline orchestrator
├── train.py                  ← Train the embedding-based classifier
├── test.py                   ← End-to-end pipeline test (no server needed)
├── requirements.txt
│
├── utils/
│   ├── preprocessor.py       ← Layer 1 — Sentence segmentation, tokenisation
│   ├── embedder.py           ← Layer 2 — Sentence-transformer embeddings
│   ├── predictor.py          ← Layer 3A — ML difficulty prediction
│   ├── analyzer.py           ← Layer 3B — Rule-based readability metrics
│   └── fusion.py             ← Layer 4 — Weighted feature fusion
│
├── model/
│   ├── readability_model.pkl ← Trained after running train.py
│   └── sentence_encoder/     ← Saved encoder (auto-created by train.py)
│
├── data/
│   └── readability_level.csv ← Your labelled dataset (text, label)
│
└── templates/
    └── index.html            ← Frontend UI
```

---

## 🚀 Setup & Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

> First run downloads `all-MiniLM-L6-v2` (~90 MB) from HuggingFace.

### 2. (Optional) Train the ML model

Provide a CSV at `data/readability_level.csv` with columns:

| text | label |
|------|-------|
| The cat sat on the mat. | Beginner |
| Epistemological frameworks... | Expert |

Valid labels: `Beginner`, `Elementary`, `Intermediate`, `Advanced`, `Expert`

```bash
python train.py
```

> If you skip this step, the app falls back to a heuristic scorer automatically.

### 3. Run tests

```bash
python test.py
```

### 4. Start the server

```bash
python app.py
```

Open: `http://127.0.0.1:5000`

---

## 🧠 Architecture

```
Input Text
   ↓
[Layer 1] Preprocessing (preprocessor.py)
   • sentence segmentation · tokenisation · cleaning
   ↓
[Layer 2] Semantic Embedding (embedder.py)
   • all-MiniLM-L6-v2 → 384-d dense vector
   ↓
          ┌─────────────────────────┐
          │    Parallel Analysis    │
          ├───────────┬─────────────┤
[Layer 3A]│ ML Score  │ Rule Scores │ [Layer 3B]
          │predictor  │  analyzer   │
          │  0–100    │ FRE,FKG,FOG │
          └───────────┴─────────────┘
   ↓
[Layer 4] Feature Fusion (fusion.py)
   • Weighted blend (default) OR secondary regression model
   → final_score (0–100)  +  final_label
   ↓
[Layer 5] JSON API Response
```

---

## 📊 Metrics Computed

| Metric | Formula | Range |
|--------|---------|-------|
| Flesch Reading Ease | 206.835 − 1.015·ASL − 84.6·ASW | 0–100 (higher = easier) |
| Flesch-Kincaid Grade | 0.39·ASL + 11.8·ASW − 15.59 | US grade level |
| Gunning Fog | 0.4·(ASL + 100·poly/words) | Years of education |
| SMOG Index | 3 + √(poly·30/sentences) | Grade level |
| Coleman-Liau | 0.0588·L − 0.296·S − 15.8 | Grade level |
| ARI | 4.71·(chars/words) + 0.5·(words/sentences) − 21.43 | Grade level |
| Type-Token Ratio | unique/total tokens | 0–1 |

---

## 🎯 Difficulty Levels

| Label | Final Score | Description |
|-------|-------------|-------------|
| Beginner | 0–20 | Short words, simple sentences |
| Elementary | 20–40 | Everyday vocabulary |
| Intermediate | 40–60 | Moderate complexity |
| Advanced | 60–80 | Academic / professional |
| Expert | 80–100 | Technical / specialist |

---

## 🔧 Extending the Project

- **Better ML model**: Replace `LogisticRegression` with LightGBM or a small MLP in `train.py`
- **Train fusion layer**: Collect labelled final scores and use `train_fusion.py` (see `fusion.py` docs)
- **Add PDF/URL input**: `PyMuPDF` or `requests` + `BeautifulSoup` → pass extracted text to `/analyze`
- **Deploy**: `gunicorn app:app` + Render / Railway / Fly.io

---

## 📦 Key Dependencies

| Package | Purpose |
|---------|---------|
| `flask` | Web server |
| `sentence-transformers` | Semantic embeddings |
| `scikit-learn` | ML classifier + utilities |
| `numpy` | Numerical operations |
| `joblib` | Model serialisation |
