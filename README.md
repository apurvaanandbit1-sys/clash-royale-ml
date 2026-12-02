# Clash Royale Match Outcome Predictor

A production-ready machine learning system and web application that predicts **intrinsic pre-match win probability** from 16-card deck compositions (8v8), trained on **100,542 high-ladder matches** while mathematically un-confounding player skill differences.

---

## Preview

| Deck Builder & Meta Presets | Matchup Probability & Insights | Offline Tactical Coach |
| :---: | :---: | :---: |
| ![Deck Builder](screenshots/matchup_builder.jpeg) | ![Matchup Prediction](screenshots/matchup_prediction.jpeg) | ![Deck Coach](screenshots/deck_coach.jpeg) |

---

## Key Engineering Highlights

- **End-to-End Data Pipeline:** Automated Supercell REST API ingestion (`collector/`) into SQLite (`database/storage.py`) with rate-limit handling, battle deduplication, and chronological 70/15/15 train/validation/test splitting (`training/splits.py`).
- **Permutation-Invariant & Anti-Symmetric Modeling:** Built a Siamese Deep Sets encoder (`models/deck_encoder.py`) paired with a skew-symmetric Bradley-Terry interaction head (`models/interaction_head.py`), mathematically guaranteeing $P(A,A) = 0.50$ and $P(A,B) + P(B,A) = 1.0$, while decoupling trophy disparity $\Delta T$ via an odd-function bias module.
- **Validation & Hybrid Guardrails:** Benchmarked against Logistic Regression, Random Forest, LightGBM, and MLP baselines on 15,082 held-out matches (`58.12%` accuracy, `0.6262` ROC-AUC, $p < 0.001$ DeLong test), and augmented with macro archetype constraints in `api/app.py` to handle out-of-distribution edge cases.
- **Low-Latency Serving & Offline Coach:** Exported the trained PyTorch model to ONNX (`models/onnx/matchup_model.onnx`, 23 KB) for sub-5ms CPU inference behind a FastAPI backend (`api/app.py`), paired with a Tailwind CSS frontend (`frontend/`) and a zero-cost rule/graph strategy advisor (`api/coach.py`).

---

## Architecture & Tech Stack

**Pipeline:** `Supercell API → SQLite → Deep Sets + Bradley-Terry (PyTorch → ONNX) → FastAPI + Tailwind UI`

**Core Stack:** Python 3.11+, PyTorch, ONNX Runtime, Scikit-Learn, FastAPI, Uvicorn, SQLite, Tailwind CSS, Docker

---

## Quickstart

```bash
git clone https://github.com/apurvaanandbit1-sys/clash-royale-ml.git
cd clash-royale-ml
python -m venv .venv && .\.venv\Scripts\activate
pip install -r requirements.txt
python -m uvicorn api.app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` for the web UI (`http://127.0.0.1:8000/docs` for OpenAPI docs).

**Run tests:** `python -m unittest discover tests` · **Training deps:** `pip install -r requirements-train.txt` · **Train:** `python train.py`

**Documentation:** See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) for system design and model specifications.

---

Built by **Apurva Anand** · [GitHub](https://github.com/apurvaanandbit1-sys) · [Email](mailto:apurvaanandbit1@gmail.com)
