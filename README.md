# ⚔️ Clash Royale Intrinsic Matchup Predictor & Tactical AI Coach

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-Inference-005CED.svg?logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![Docker Ready](https://img.shields.io/badge/Docker-Ready-2496ED.svg?logo=docker&logoColor=white)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An end-to-end Machine Learning system and interactive web application designed to isolate and predict **intrinsic card-level matchup win probabilities** ($P(A, B)$) between two 8-card Clash Royale decks under equal player skill, paired with **Coach Royale** — a zero-cost, offline tactical AI advisor for deck diagnostics and card synergies.

---

## 🌟 Key Features

- **🎮 Interactive Clash Royale Arcade UI**:
  - Full modern responsive web application styled with Tailwind CSS, custom Supercell-inspired fonts, and vibrant King Blue vs. King Red aesthetic.
  - Interactive 115+ card library dock with real-time elixir cost calculations, search filtering, and Evolution slots.
  - **Famous Meta Decks Dropdown**: 1-click loading for 22 iconic competitive archetypes (*Hog 2.6, 2.8 Hog EQ, Pekka Bridge Spam, Log Bait 3.3, LavaLoon, Golem Beatdown, SplashYard, Miner Poison, etc.*).
  - 3D Gold Battle Button triggering instantaneous ONNX model inference (<5ms latency).
- **🧠 Zero-Cost Offline Tactical AI Advisor ("Coach Royale")**:
  - Embedded conversational strategy assistant for card swaps, counter analysis, and deck diagnostics.
  - Operates **100% offline at $0 cost** with zero external API dependencies or paid LLM tokens, powered by tactical knowledge graphs and heuristic rule engines.
- **🔬 Skill-Unconfounded Siamese Deep Learning Architecture**:
  - **Deep Sets Permutation Invariance**: A deck is an unordered set of 8 cards; card order never impacts the prediction.
  - **Skew-Symmetric Bradley-Terry Head**: Guarantees mathematical anti-symmetry ($P(A, B) = 1.0 - P(B, A)$) and self-identity ($P(A, A) \equiv 50.0\%$).
  - **Skill Difference Decoupling**: Models player trophy differentials during training via an odd function $f(\Delta T)$ and eliminates it at inference ($\Delta T = 0$), revealing pure card-level advantages.
  - **Hybrid Heuristic Constraint Layer**: Incorporates domain-specific safeguards for non-linear archetype boundaries (e.g., spirit oversaturation, zero-threat meme decks).
- **🚀 Production-Ready & Ultra-Lightweight**:
  - Exported to ONNX runtime (23 KB model artifact, <150MB memory footprint).
  - Containerized with Docker and ready for 1-click deployment on Render, Hugging Face Spaces, or Railway.

---

## 📐 How It Works (Core Math & Architecture)

In competitive player-versus-player games like Clash Royale, public ladder match outcomes are heavily confounded by differences in player skill and trophies. A top-200 Ultimate Champion player playing a weak deck will still beat an average player, creating false correlation signals.

This system isolates the pure card-level interaction advantage using a custom Siamese Neural Network:

```
Deck A (8 Card IDs) ──► Embedding (d=16) ──► MLP ──► Deep Sets Avg Pool ──► v_A ┐
                                                                                 ├─► Bilinear W = M - M^T ──► σ(v_A^T W v_B) = P(A, B)
Deck B (8 Card IDs) ──► Embedding (d=16) ──► MLP ──► Deep Sets Avg Pool ──► v_B ┘
```

### 1. Permutation Invariance (Deep Sets)
A deck is an unordered set of 8 cards. Shuffling card slots in the UI must produce the identical vector:
$$v_{\text{deck}} = \frac{1}{8} \sum_{i=1}^{8} \text{MLP}(E(c_i))$$
Each card ID maps to a trainable 16-dimensional embedding $E(c_i)$. A shared multi-layer perceptron (MLP) projects this embedding before computing the permutation-invariant average.

### 2. Skew-Symmetric Matchup Head
If Deck A has a $60\%$ probability of defeating Deck B, Deck B must strictly have a $40\%$ probability of defeating Deck A. Additionally, any deck facing a mirror of itself must yield an exact $50\%$ tie.

We compute the matchup logit $\theta(A, B)$ using a skew-symmetric bilinear form:
$$\theta(A, B) = v_A^T W v_B, \quad W = M - M^T$$

Because $W$ is anti-symmetric ($W^T = -W$):
* **Self-Symmetry**: $\theta(A, A) = v_A^T W v_A = 0 \implies P(A, A) = \sigma(0) = 50.0\%$
* **Anti-Symmetry**: $\theta(B, A) = v_B^T W v_A = (v_A^T W^T v_B)^T = -v_A^T W v_B = -\theta(A, B) \implies P(B, A) = 1.0 - P(A, B)$

### 3. Un-confounding Player Skill
During training on ladder matches, player skill differences are modeled as an odd-function bias $f(\Delta T)$ calculated from trophy difference $\Delta T = T_A - T_B$:
$$f(\Delta T) = \frac{h(\Delta T) - h(-\Delta T)}{2}$$
During evaluation and production serving, setting $\Delta T = 0$ strictly sets $f(0) = 0$, completely isolating the intrinsic card advantage.

---

## 📊 Experimental Results & Scientific Benchmarks

Evaluating models on the held-out chronological test split of **15,082 matches** (from a 100,542-match high-ladder corpus):

| Model Architecture | Test Accuracy | ROC-AUC | Log Loss | Brier Score | ECE (Calibration) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Guess** | 50.36% | 0.5000 | 0.6931 | 0.2500 | 4.25% |
| **Logistic Regression (Tuned L2)** | 58.08% | 0.6169 | 0.6702 | 0.2388 | 3.77% |
| **LightGBM Baseline** | 57.97% | 0.6175 | 0.6726 | 0.2399 | 4.47% |
| **MatchupModel (Deep Sets + Bradley-Terry)** | **58.12%** | **0.6262** | **0.6670** | **0.2373** | **4.04%** |

### Statistical Significance
- **ROC-AUC (+0.0093 gain)**: **Statistically significant** ($p < 0.001$, DeLong test, 95% CI $[0.0073, 0.0141]$ excludes zero). The Siamese model is measurably superior at ranking matchup quality.
- **Brier Score (-0.0015 improvement)**: **Statistically significant** (MSE difference 95% CI $[0.0013, 0.0025]$ excludes zero), demonstrating well-calibrated confidence.
- **Card Overlap Sensitivity**: Tested across shared card overlaps $|D_A \cap D_B| \in [0, 8]$; probabilities remain centered around $0.50$ without sign inversion or ordering bugs.

---

## 🏗️ Repository Architecture

```
clash-royale-ml/
├── api/
│   ├── app.py                     # FastAPI production server & ONNX runtime inference
│   └── coach.py                   # Coach Royale offline AI strategy & card advisor
├── frontend/
│   ├── index.html                 # Main Clash Royale arcade UI (Tailwind CSS)
│   ├── coach.html                 # Coach Royale AI chat & strategy interface
│   └── js/
│       └── app.js                 # Dynamic deck selection, famous decks & state management
├── features/
│   ├── card_library.json          # 115+ card catalog (elixir, type, image URLs, evos)
│   ├── famous_decks.json          # 22 competitive meta deck presets
│   └── knowledge/
│       └── card_knowledge.json    # Archetype synergy & counter graphs
├── models/
│   ├── onnx/
│   │   └── matchup_model.onnx     # Production ONNX model artifact (23 KB)
│   └── checkpoints/               # PyTorch training weights
├── scripts/
│   ├── build_famous_decks.py      # Meta decks builder script
│   ├── generate_contrastive_training_data.py # Synthetic constraint dataset pipeline
│   └── auditing/                  # Data integrity & validation audit scripts
├── tests/                         # Full automated test suite (29 tests passing)
├── Dockerfile                     # Production containerization
├── render.yaml                    # One-click Render infrastructure as code
└── requirements.txt               # Lightweight runtime dependencies
```

---

## ⚡ Quickstart

### 1. Clone & Install
```bash
git clone https://github.com/apurvaanandbit1-sys/clash-royale-ml.git
cd clash-royale-ml

# Install lightweight runtime dependencies (FastAPI + ONNX Runtime, <50MB)
pip install -r requirements.txt

# (Optional) For PyTorch model retraining & data generation:
# pip install -r requirements-train.txt
```

### 2. Run the Web Application Locally
```bash
python -m uvicorn api.app:app --host 127.0.0.1 --port 8000 --reload
```
Open your browser to:
- **Interactive Matchup Predictor & Coach Royale**: [http://127.0.0.1:8000](http://127.0.0.1:8000) (Click "Coach Royale 🧠" in header for live strategy chat)
- **Interactive Swagger API Docs**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

### 3. Run Automated Tests
```bash
python -m unittest discover tests
```

---

## 🐳 Docker & Cloud Deployment

### Running with Docker
```bash
# Build the container image
docker build -t clash-royale-ml .

# Run the container
docker run -p 8000:8000 clash-royale-ml
```

### Free Cloud Deployment Options

#### Option A: Deploy to Render (Recommended)
1. Fork or push this repository to your GitHub account.
2. Sign up at [Render.com](https://render.com) (Free Tier).
3. Click **New +** -> **Web Service** -> Connect `clash-royale-ml`.
4. Render will auto-detect the configuration from [`render.yaml`](render.yaml):
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `uvicorn api.app:app --host 0.0.0.0 --port $PORT`
5. Click **Create Web Service**. Your live URL will be ready in under 2 minutes!

#### Option B: Deploy to Hugging Face Spaces
1. Create a new Space on [Hugging Face](https://huggingface.co/spaces).
2. Select **Docker** as the SDK.
3. Push this repository to your HF Space remote.

---

## 📜 License & Citation

Distributed under the MIT License. See `LICENSE` for more information.

```bibtex
@misc{clash_royale_predictor_2026,
  author = {Apurv Anand},
  title = {Clash Royale Intrinsic Matchup Predictor & Tactical AI Coach},
  year = {2026},
  publisher = {GitHub},
  howpublished = {\url{https://github.com/apurvaanandbit1-sys/clash-royale-ml}}
}
```
