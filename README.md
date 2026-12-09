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

## v2 Features

- **Player Tag Lookup & Battle Audit (`GET /api/player/{tag}`, `/battles`):** Looks up any Clash Royale player via the Supercell API (with bounded 60s TTL cache and automatic `artifacts/sample_player.json` fallback), filters strictly to competitive 1v1 modes, and scores recent battles for **Model vs. Reality** (`Actual` vs. `Expected` win rate, `Upset Wins`, `Tough Losses`).
- **Live Calibration (`GET /api/calibration`):** Aggregates persisted live battle audits into reliability bins (`[0.3-0.4]` through `[0.7-0.8]`) with a level-matched (`|ΔLvl| <= 1.5`) filter.
- **JWT Auth & Saved Decks (`/api/auth/*`):** Timing-safe `bcrypt` + `HS256` JWT accounts (`register`, `login`, `me`, `tag` linking) and per-user saved deck CRUD (up to 20 decks).

---

## Local Setup

```bash
git clone https://github.com/apurvaanandbit1-sys/clash-royale-ml.git
cd clash-royale-ml
python -m venv .venv
# Windows: .\.venv\Scripts\activate | macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # set JWT_SECRET (and optional CR_API_KEY)
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` for the web UI, or `http://127.0.0.1:8000/docs` for the OpenAPI docs.

### Running the tests

The unit tests require `requirements-dev.txt` (not only `requirements.txt`):

```bash
pip install -r requirements-dev.txt
python -m unittest discover tests -v
```

### Reproducing the results

The raw match database (`data/clashroyale.db`) is not included in the repository. Saved evaluation outputs (including the **100,542** matches, Logistic Regression ROC-AUC **0.6086**, and final DL-3 ROC-AUC **0.6394**) are preserved in [`notebooks/01_experiments_and_evaluation.ipynb`](notebooks/01_experiments_and_evaluation.ipynb).

```bash
# Optional: re-run training / ONNX export if you have data/clashroyale.db
python -m ml.train --db data/clashroyale.db --epochs 6
python -m ml.export_onnx
```

### Docker & Render Deployment

```bash
docker build -t clash-royale-ml .
docker run -p 8000:8000 -e JWT_SECRET=change-me clash-royale-ml
```

**Render free-tier notes (`render.yaml`):**
- Runs as a single Uvicorn worker (`--workers 1`) with `healthCheckPath: /health` and an auto-generated `JWT_SECRET`.
- SQLite (`APP_DB_PATH=data/app.db`) uses ephemeral local disk on the free tier unless a persistent disk is mounted at `/data` (in which case set `APP_DB_PATH=/data/app.db`).
- If `CR_API_KEY` is unset or the Supercell API is unreachable/IP-restricted from the cloud host (or use `CR_API_BASE_URL=https://proxy.royaleapi.dev/v1`), the app automatically falls back to cached data or `artifacts/sample_player.json` and displays a **Demo Data** banner.

---

## Documentation & Lab Notebook

- [`notebooks/01_experiments_and_evaluation.ipynb`](notebooks/01_experiments_and_evaluation.ipynb) — Executed experiments, baselines, PyTorch training, calibration, and ONNX export
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md)

Built by **Apurva Anand** · [GitHub](https://github.com/apurvaanandbit1-sys) · [Email](mailto:apurvaanandbit1@gmail.com)
