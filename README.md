# ⚔️ Clash Royale Matchup Predictor & Tactical AI Coach

> An end-to-end Machine Learning system and interactive web app that predicts **intrinsic card-level win rates** in Clash Royale by un-confounding player skill, built with PyTorch, ONNX, FastAPI, and Tailwind CSS.

**Developer:** **Apurv Anand** ([@apurvaanandbit1-sys](https://github.com/apurvaanandbit1-sys))  
**Tech Stack:** Python 3.11+ • PyTorch • ONNX Runtime • FastAPI • Tailwind CSS • Docker  
**Status:** Live & Production Ready (<5ms inference latency, 100% offline tactical coach)

---

## 🎯 Why I Built This

I play Clash Royale and love competitive strategy games. But whenever I looked at public stats sites (like RoyaleAPI), one major problem bothered me: **raw win rates are heavily confounded by player trophies and skill**.

A top-tier Ultimate Champion player can win matches even with a troll deck, making weak decks look viable in aggregate stats. Conversely, average players often lose with mathematically superior decks. Standard models trained on match logs end up learning player trophy differences instead of pure card-level counters.

I built this project to solve that:
1. **Isolate Intrinsic Deck Advantage**: Measure the pure matchup advantage between two 8-card decks under strictly equal player skill.
2. **Guarantee Mathematical Game Logic**: Ensure swapping deck order flips the probability ($P(A, B) = 1 - P(B, A)$) and mirror matches are exactly 50%.
3. **Build an Arcade Web App & Strategy Coach**: An intuitive, fast UI featuring 22 meta archetypes and an offline strategy coach that costs $0 to run.

---

## ✨ Features at a Glance

### 1. 🎮 Clash Royale Arcade Web App
- **King Blue vs. King Red UI**: Styled with modern Tailwind CSS and custom Supercell-inspired fonts and colors.
- **Interactive Card Library**: Search and filter across 115+ cards with live average elixir calculation and Evolution slots.
- **Famous Meta Decks Dropdown**: 1-click loading for 22 iconic competitive archetypes (*Hog 2.6, 2.8 Hog EQ, Pekka Bridge Spam, Log Bait 3.3, LavaLoon, Golem Beatdown, SplashYard, Miner Poison*, etc.).
- **Sub-5ms Inference**: Powered by ONNX Runtime on CPU (<150MB RAM footprint).

### 2. 🧠 "Coach Royale" — Offline AI Tactical Guide
- Embedded strategy advisor for deck diagnosis, card swap suggestions, and counter play.
- **Zero API costs & zero token latency**: Runs 100% offline using tactical knowledge graphs and heuristic rule engines (no OpenAI or Gemini API keys needed).

### 3. 🔬 Custom Siamese Deep Learning Architecture
- **Deep Sets (Permutation Invariance)**: In Clash Royale, card order in your deck does not matter. The model uses Deep Sets average pooling $\frac{1}{8}\sum \text{MLP}(E(c_i))$ so card placement never changes the vector.
- **Skew-Symmetric Bilinear Head**: By structuring the interaction weights as $W = M - M^T$, self-symmetry ($P(A, A) \equiv 50\%$) and anti-symmetry ($P(A, B) = 1.0 - P(B, A)$) are mathematically guaranteed.
- **Skill Un-confounding**: Models trophy disparity $\Delta T$ during training using an odd function $f(\Delta T)$ and zeroes it out during inference ($\Delta T = 0$) to isolate pure deck strength.
- **Hybrid Heuristic Guardrails**: Detects meme composition boundaries (e.g., spirit oversaturation, zero-threat decks) to avoid blind spots of pure linear pooling.

---

## 📊 Benchmark Results & Takeaways

Trained and evaluated on **100,542 high-ladder matches** (>8,500 trophies) with a chronological 15,082-match test split:

| Model Architecture | Test Accuracy | ROC-AUC | Log Loss | Brier Score | ECE |
|---|:---:|:---:|:---:|:---:|:---:|
| **Random Guess** | 50.36% | 0.5000 | 0.6931 | 0.2500 | 4.25% |
| **Logistic Regression (Tuned L2)** | 58.08% | 0.6169 | 0.6702 | 0.2388 | 3.77% |
| **LightGBM Baseline** | 57.97% | 0.6175 | 0.6726 | 0.2399 | 4.47% |
| **My MatchupModel (Deep Sets + Bradley-Terry)** | **58.12%** | **0.6262** | **0.6670** | **0.2373** | **4.04%** |

### The Honest Engineering Finding
In a real-time game dominated by micro-placements, reaction time, and cycle rotations, deck composition alone provides a **modest but genuine signal** (~58.1% accuracy / 0.626 ROC-AUC).

The real win here is **ranking quality and calibration**: my Siamese model achieved a statistically significant ROC-AUC gain ($p < 0.001$, DeLong test) and significantly lower Brier error than classical baselines, giving calibrated probabilities rather than erratic guesses.

---

## 🛠️ Project Structure

```
clash-royale-ml/
├── api/
│   ├── app.py                     # FastAPI backend & ONNX inference engine
│   └── coach.py                   # Coach Royale offline tactical advisor
├── frontend/
│   ├── index.html                 # Arcade UI with card builder & famous decks
│   └── js/app.js                  # Frontend state, dock picker & modal logic
├── features/
│   ├── card_library.json          # 115+ cards data (elixir, evo slots, stats)
│   ├── famous_decks.json          # 22 competitive meta deck definitions
│   └── knowledge/card_knowledge.json # Card synergies, counters & tags
├── models/
│   ├── onnx/matchup_model.onnx    # Lightweight ONNX artifact (23 KB)
│   ├── deck_encoder.py            # Deep Sets encoder implementation
│   └── interaction_head.py        # Skew-symmetric Bradley-Terry head
├── scripts/
│   ├── generate_contrastive_training_data.py # Synthetic dataset generator
│   └── build_famous_decks.py      # Meta archetypes compiler
├── tests/                         # 29 unit tests (100% passing)
├── Dockerfile                     # Optimized container image
├── render.yaml                    # Free cloud deployment blueprint
└── requirements.txt               # Lightweight runtime dependencies (<50MB)
```

---

## 🚀 Getting Started

### 1. Clone & Install
```bash
git clone https://github.com/apurvaanandbit1-sys/clash-royale-ml.git
cd clash-royale-ml

# Install runtime dependencies (super lightweight, <50MB)
pip install -r requirements.txt
```

*(Note: If you want to run offline PyTorch retraining or dataset scripts, install `pip install -r requirements-train.txt`)*

### 2. Run the App
```bash
python -m uvicorn api.app:app --host 127.0.0.1 --port 8000 --reload
```
Open your browser to:
- **Web App**: [http://127.0.0.1:8000](http://127.0.0.1:8000)
- **Interactive Swagger Docs**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

### 3. Run Unit Tests
```bash
python -m unittest discover tests
```

### 4. Run via Docker
```bash
docker build -t clash-royale-ml .
docker run -p 8000:8000 clash-royale-ml
```

---

## 👤 Author & Connect

Built with ⚔️ by **Apurv Anand**

- **GitHub**: [@apurvaanandbit1-sys](https://github.com/apurvaanandbit1-sys)
- **Email**: [apurvaanandbit1@gmail.com](mailto:apurvaanandbit1@gmail.com)

If you have feedback, questions about the ML architecture, or want to discuss game balance, feel free to reach out or open an issue!
