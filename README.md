# Clash Royale Matchup Predictor

A full-stack ML web app that predicts pre-match win probabilities between two 8-card Clash Royale decks. Trained on **100,542 high-ladder matches** (>8,500 trophies) collected from the Supercell API, it separates card-level matchup advantage from player skill differences and serves predictions in under 5 ms via ONNX Runtime.

---

## Problem & Architecture

In ladder play, a match outcome reflects both **deck matchup** and **player skill/trophy gap**. Standard classifiers either leak trophy advantage into card weights or depend on which player is listed first (`P(A, B) + P(B, A) != 1`).

```text
Supercell API -> SQLite (ml/collect.py) -> PyTorch Training (ml/train.py) -> ONNX Model (artifacts/matchup_model.onnx) -> FastAPI + Tailwind UI (app/ + frontend/)
```

- **Backend (`app/`):** FastAPI server (`app/main.py`) running ONNX Runtime inference, macro deck-composition guardrails, and an offline rule-based strategy advisor (`app/coach.py`).
- **Frontend (`frontend/`):** Vanilla JS + Tailwind CSS deck builder, matchup meter, and Coach Royale chat panel.
- **ML Pipeline (`ml/`):** Supercell API crawler, chronological 70/15/15 dataset splitter, baseline benchmarks, Siamese Deep Sets + Bradley-Terry PyTorch model, and ONNX exporter.
- **Artifacts (`artifacts/`):** Exported `matchup_model.onnx` (23 KB), frozen `matchup_model.pt` weights (for t-SNE card embeddings), `card_library.json`, `card_knowledge.json`, and `famous_decks.json`.

---

## Preview

| Deck Builder & Meta Presets | Matchup Probability & Insights | Offline Tactical Coach |
| :---: | :---: | :---: |
| ![Deck Builder](screenshots/matchup_builder.jpeg) | ![Matchup Prediction](screenshots/matchup_prediction.jpeg) | ![Deck Coach](screenshots/deck_coach.jpeg) |

---

## Experiments, Failures & Benchmarks

All models were evaluated on a chronological **15,082-match held-out test split** (15% of 100,542 total matches):

| Approach | Test Accuracy | ROC-AUC | Key Finding / Failure Mode |
| :--- | :---: | :---: | :--- |
| **Logistic Regression** (one-hot + trophy diff) | 56.30% | 0.6086 | Linear baseline; treats each card independently and cannot learn deck-vs-deck interactions or enforce swap symmetry. |
| **LightGBM** (with `trophy_diff` vs. deck-only) | 55.20% / 55.61% | 0.6078 / 0.6129 | Overfits on sparse 244-D one-hot vectors without permutation invariance or swap symmetry. |
| **Symmetric Neural Net** (Deep Sets + Skew-Symmetric Bradley-Terry) | 59.61% | 0.6352 | Enforces `P(A, B) + P(B, A) = 1.0` and `P(A, A) = 0.5` (`W = M - M^T`) with odd `SkillDifference`, trained on 90,371 level-parity (`|dLvl| <= 1.5`) competitive matches. |
| **Evo-Aware Cross-Deck Interaction Net (`DL-3`)** (`ml/model.py`) | **60.12%** | **0.6394** | Adds per-card Evolution slot embeddings (`p1_evo_mask`, `p2_evo_mask`) and antisymmetric `[v_A, v_B, \|v_A - v_B\|, v_A * v_B]` interaction head (`0.2345` Brier, `3.25%` ECE), exported to `artifacts/matchup_model.onnx` (33 KB, `0.10 ms` CPU). |
| **Antisymmetric Logit-Space Interaction Layer** (`app/interactions.py` + ONNX) | Production | Production | Symmetrizes raw ONNX logits, normalizes base + Evolution cards (`1.20x` role weight), and adds a `tanh`-capped multi-axis counter shift (Air, Ground/Tank-Killer, Swarm, Reset) + meme-deck guardrails while preserving `P(A, B) + P(B, A) = 1.0`. |

**Known limitation:** On mirror matchups sharing >= 6 cards, accuracy drops to **45.00%** because unordered 8-card sets do not capture starting hand order, cycle timing, or tile placement.

---

## Local Setup

```bash
git clone https://github.com/apurvaanandbit1-sys/clash-royale-ml.git
cd clash-royale-ml
python -m venv .venv
# Windows: .\.venv\Scripts\activate | macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` for the web UI, or `http://127.0.0.1:8000/docs` for the OpenAPI docs.

### Run Tests & Training

```bash
# Run unit tests
python -m unittest discover tests -v

# Optional: install training dependencies and run training / ONNX export
pip install -r requirements-train.txt
python -m ml.train --dataset matches_with_features.parquet --epochs 5
python -m ml.export_onnx
```

### Docker

```bash
docker build -t clash-royale-ml .
docker run -p 8000:8000 clash-royale-ml
```

---

## Documentation & Lab Notebook

- [`notebooks/01_experiments_and_evaluation.ipynb`](notebooks/01_experiments_and_evaluation.ipynb) — Executed experiments, baselines, PyTorch training, calibration, and ONNX export
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md)

Built by **Apurva Anand** · [GitHub](https://github.com/apurvaanandbit1-sys) · [Email](mailto:apurvaanandbit1@gmail.com)
