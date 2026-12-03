import json
import yaml
import numpy as np
import onnxruntime as ort
from pathlib import Path
from typing import List, Dict, Optional, Any
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sklearn.manifold import TSNE

from app.interactions import compute_antisymmetric_interaction, normalize_deck

PROJECT_ROOT = Path(__file__).resolve().parent.parent

app = FastAPI(
    title="Clash Royale Intrinsic Matchup Predictor API",
    description="Production API for Clash Royale deck matchup prediction and card embedding analysis.",
    version="1.0.0"
)

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global runtime state
onnx_session: Optional[ort.InferenceSession] = None
card_to_idx: Dict[str, int] = {}
idx_to_card: Dict[int, str] = {}
cards_library_data: Dict[str, dict] = {}
meta_deck_cache: Dict[str, float] = {}
embeddings_2d: Dict[str, List[float]] = {}
num_cards: int = 0

class PredictRequest(BaseModel):
    p1_deck: List[int] = Field(..., description="List of 8 card IDs for Player A")
    p2_deck: List[int] = Field(..., description="List of 8 card IDs for Player B")
    trophy_diff: float = Field(0.0, description="Trophy difference (Player A - Player B). Defaults to 0.0 for intrinsic matchup.")
    p1_evos: List[int] = Field(default_factory=list, description="List of card IDs active as Evolutions in Player A deck")
    p2_evos: List[int] = Field(default_factory=list, description="List of card IDs active as Evolutions in Player B deck")

class PredictResponse(BaseModel):
    win_probability: float
    categorical_band: str
    cached: bool
    model_version: str = "v1.0_hybrid_deepsets"
    p1_composition: Dict[str, Any] = Field(default_factory=dict)
    p2_composition: Dict[str, Any] = Field(default_factory=dict)
    insights: List[str] = Field(default_factory=list)

class SimilarityRequest(BaseModel):
    deck: List[int] = Field(..., description="List of 8 card IDs")
    top_k: int = Field(5, description="Number of nearest decks to retrieve")

@app.on_event("startup")
def startup_event():
    global onnx_session, card_to_idx, idx_to_card, num_cards, embeddings_2d, meta_deck_cache, cards_library_data
    
    # 1. Load card library from artifacts/
    card_lib_path = PROJECT_ROOT / "artifacts" / "card_library.json"
        
    if card_lib_path.exists():
        with open(card_lib_path, "r", encoding="utf-8") as f:
            cards_library_data = json.load(f)
        sorted_ids = sorted(list(cards_library_data.keys()))
        card_to_idx = {str(cid): idx for idx, cid in enumerate(sorted_ids)}
        idx_to_card = {idx: str(cid) for idx, cid in enumerate(sorted_ids)}
        num_cards = len(card_to_idx)
    else:
        num_cards = 122
        card_to_idx = {str(i): i for i in range(122)}
        idx_to_card = {i: str(i) for i in range(122)}

    # 1.1 Load Card Knowledge base for deck composition evaluation
    global card_knowledge_data, win_conditions_set
    knowledge_path = PROJECT_ROOT / "artifacts" / "card_knowledge.json"
    if knowledge_path.exists():
        with open(knowledge_path, "r", encoding="utf-8") as f:
            card_knowledge_data = json.load(f)
        win_conditions_set = {
            name for name, k in card_knowledge_data.items()
            if k.get("strategic", {}).get("win_condition") is True
        }
        
    # 2. Load ONNX model
    onnx_path = PROJECT_ROOT / "artifacts" / "matchup_model.onnx"
    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX model missing at {onnx_path}. Run python -m ml.export_onnx first.")
    onnx_session = ort.InferenceSession(str(onnx_path))
    
    # 3. Load card embeddings & precompute 2D projection (tied to matchup_model.pt)
    ckpt_path = PROJECT_ROOT / "artifacts" / "matchup_model.pt"
    if ckpt_path.exists():
        try:
            import torch
            ckpt = torch.load(ckpt_path, map_location="cpu")
            state_dict = ckpt.get("model_state", ckpt)
            if "encoder.embeddings.weight" in state_dict:
                emb_weights = state_dict["encoder.embeddings.weight"].numpy()
                tsne = TSNE(n_components=2, random_state=42, perplexity=min(15, num_cards - 1))
                coords_2d = tsne.fit_transform(emb_weights)
                for i in range(len(coords_2d)):
                    cid = idx_to_card.get(i, str(i))
                    embeddings_2d[cid] = [float(coords_2d[i, 0]), float(coords_2d[i, 1])]
        except ImportError:
            pass

    # 4. Precompute top meta decks cache
    meta_deck_cache = {}

# Global knowledge state
card_knowledge_data: Dict[str, dict] = {}
win_conditions_set = set()

SECONDARY_THREATS_SET = {
    "P.E.K.K.A", "Mega Knight", "Bandit", "Royal Ghost", "Sparky", 
    "Elite Barbarians", "Mini P.E.K.K.A", "Lumberjack", "Dark Prince"
}

def evaluate_deck_structure(deck_ids: List[int], evos: List[int]):
    norm_cards = normalize_deck(deck_ids, evos, cards_library_data, card_knowledge_data)
    names = [c.canonical_name for c in norm_cards]
    elixirs = [cards_library_data.get(str(cid), {}).get("elixir", 3) for cid in deck_ids if isinstance(cards_library_data.get(str(cid), {}).get("elixir"), (int, float))]
    avg_elixir = round(sum(elixirs) / len(elixirs), 1) if elixirs else 3.0

    spells = [cid for cid in deck_ids if str(cid).startswith("28")]
    troops = [cid for cid in deck_ids if str(cid).startswith("26")]
    buildings = [cid for cid in deck_ids if str(cid).startswith("27")]
    wcs = [n for n in names if n in win_conditions_set]
    threats = [n for n in names if n in SECONDARY_THREATS_SET or n in {"P.E.K.K.A.", "Mini P.E.K.K.A."}]
    spirits = [n for n in names if "Spirit" in n]
    
    score = 0.0
    insights = []
    
    # 1. Win conditions & Primary Threats
    if len(wcs) == 0:
        if len(threats) > 0:
            score += 0.2
            insights.append(f"Bridge pressure / counterpush threat archetype ({', '.join(threats[:2])})")
        else:
            score -= 2.8
            insights.append("No win condition or primary threat (cannot deal tower damage)")
    elif len(wcs) >= 3:
        score -= 0.4
        insights.append(f"Heavy deck with {len(wcs)} win conditions")
        
    # 2. Spells
    if len(spells) >= 4:
        penalty = (len(spells) - 3) * 1.8
        score -= penalty
        insights.append(f"Excessive spell count ({len(spells)} spells) - cannot defend sustained pushes")
    elif len(spells) == 0:
        score -= 0.4
        insights.append("Zero spells (lacks quick resets and direct tower finish)")
        
    # 3. Troops & Spirits
    if len(troops) == 0:
        score -= 3.5
        insights.append("Zero troops! Incapable of stopping incoming attacks")
    elif len(troops) <= 2:
        score -= 1.0
        insights.append("Critically low troop count")

    # 3.1 Spirit Oversaturation (3+ self-destructing spirits)
    if len(spirits) >= 3:
        spirit_penalty = (len(spirits) - 1) * 2.0
        score -= spirit_penalty
        insights.append(f"Excessive spirits ({len(spirits)} spirits) - self-destructing units lack persistent board presence")

    # 3.2 Ultra-Low Elixir Meme Check (<2.2 elixir with no heavy threat or win condition)
    if avg_elixir < 2.2 and len(wcs) == 0 and len(threats) == 0:
        score -= 3.5
        insights.append(f"Unviable ultra-low elixir ({avg_elixir} avg) meme cycle with zero tank or threat")
        
    # 4. Evolution slot info (numerical Evo scaling is handled in app/interactions.py)
    if len(evos) > 0:
        insights.append(f"{len(evos)} Evolution slot(s) active (1.20x role weight)")

    stats = {
        "win_conditions": len(wcs),
        "threats": len(threats),
        "spells": len(spells),
        "troops": len(troops),
        "buildings": len(buildings),
        "evolutions": len(evos),
        "avg_elixir": avg_elixir
    }
    return score, stats, insights

def get_categorical_band(prob: float) -> str:
    if prob >= 0.65:
        return "Decisively Favored"
    elif prob >= 0.55:
        return "Slightly Favored"
    elif prob >= 0.45:
        return "Even Matchup"
    elif prob >= 0.35:
        return "Slightly Unfavored"
    else:
        return "Decisively Unfavored"

def deck_key(p1_deck: List[int], p2_deck: List[int], p1_evos: List[int], p2_evos: List[int]) -> str:
    s1 = "-".join(sorted([str(c) for c in p1_deck]))
    s2 = "-".join(sorted([str(c) for c in p2_deck]))
    e1 = "-".join(sorted([str(c) for c in p1_evos]))
    e2 = "-".join(sorted([str(c) for c in p2_evos]))
    return f"{s1}_{s2}_{e1}_{e2}"

@app.post("/predict", response_model=PredictResponse)
def predict_matchup(req: PredictRequest):
    if len(req.p1_deck) != 8 or len(req.p2_deck) != 8:
        raise HTTPException(status_code=400, detail="Decks must contain exactly 8 card IDs.")
        
    key = deck_key(req.p1_deck, req.p2_deck, req.p1_evos, req.p2_evos)
    if key in meta_deck_cache and req.trophy_diff == 0.0:
        prob = meta_deck_cache[key]
        p1_score, p1_comp, p1_insights = evaluate_deck_structure(req.p1_deck, req.p1_evos)
        p2_score, p2_comp, p2_insights = evaluate_deck_structure(req.p2_deck, req.p2_evos)
        all_insights = [f"Player: {i}" for i in p1_insights] + [f"Opponent: {i}" for i in p2_insights]
        return PredictResponse(
            win_probability=prob,
            categorical_band=get_categorical_band(prob),
            cached=True,
            p1_composition=p1_comp,
            p2_composition=p2_comp,
            insights=all_insights
        )
        
    p1_indices = [card_to_idx.get(str(c), 0) for c in req.p1_deck]
    p2_indices = [card_to_idx.get(str(c), 0) for c in req.p2_deck]
    
    p1_indices = [card_to_idx.get(str(c), 0) for c in req.p1_deck]
    p2_indices = [card_to_idx.get(str(c), 0) for c in req.p2_deck]
    p1_evo_set = {str(e) for e in req.p1_evos}
    p2_evo_set = {str(e) for e in req.p2_evos}
    p1_evo_mask = [1 if str(c) in p1_evo_set else 0 for c in req.p1_deck]
    p2_evo_mask = [1 if str(c) in p2_evo_set else 0 for c in req.p2_deck]

    p1_arr = np.array([p1_indices], dtype=np.int64)
    p2_arr = np.array([p2_indices], dtype=np.int64)
    td_arr = np.array([[req.trophy_diff]], dtype=np.float32)
    e1_arr = np.array([p1_evo_mask], dtype=np.int64)
    e2_arr = np.array([p2_evo_mask], dtype=np.int64)

    ort_input_names = {inp.name for inp in onnx_session.get_inputs()}

    def _run_onnx(d1, d2, td, ev1, ev2) -> float:
        feed = {"p1_deck": d1, "p2_deck": d2, "trophy_diff": td}
        if "p1_evo_mask" in ort_input_names:
            feed["p1_evo_mask"] = ev1
            feed["p2_evo_mask"] = ev2
        return float(onnx_session.run(None, feed)[0][0][0])

    # Symmetrize raw ONNX logit: z_model = 0.5 * (logit(A, B) - logit(B, A))
    raw_ab = _run_onnx(p1_arr, p2_arr, td_arr, e1_arr, e2_arr)
    raw_ba = _run_onnx(p2_arr, p1_arr, -td_arr, e2_arr, e1_arr)

    def _to_logit(p: float) -> float:
        clamped = max(1e-5, min(1.0 - 1e-5, p))
        return float(np.log(clamped / (1.0 - clamped)))

    z_model = 0.5 * (_to_logit(raw_ab) - _to_logit(raw_ba))

    # Antisymmetric multi-axis interaction layer + structural meme-deck guardrails
    _counter_ab, interaction_shift, counter_reasons = compute_antisymmetric_interaction(
        req.p1_deck, req.p2_deck, req.p1_evos, req.p2_evos, cards_library_data, card_knowledge_data
    )
    p1_score, p1_comp, p1_insights = evaluate_deck_structure(req.p1_deck, req.p1_evos)
    p2_score, p2_comp, p2_insights = evaluate_deck_structure(req.p2_deck, req.p2_evos)

    adjusted_logit = z_model + interaction_shift + (p1_score - p2_score)
    final_prob = float(1.0 / (1.0 + np.exp(-adjusted_logit)))

    # Cache intrinsic predictions
    if req.trophy_diff == 0.0:
        meta_deck_cache[key] = final_prob

    all_insights = (
        counter_reasons
        + [f"Your Deck: {i}" for i in p1_insights]
        + [f"Opponent Deck: {i}" for i in p2_insights]
    )
    
    return PredictResponse(
        win_probability=final_prob,
        categorical_band=get_categorical_band(final_prob),
        cached=False,
        p1_composition=p1_comp,
        p2_composition=p2_comp,
        insights=all_insights
    )

@app.get("/embeddings")
def get_card_embeddings():
    """
    Returns 2D t-SNE coordinate projections of all 122 card embeddings.
    NOTE: Embeddings are explicitly tied to frozen checkpoint 'sprint13_matchup_model.pt'
    due to rotational invariance of average pooled Deep Sets space across retraining runs.
    """
    return {
        "checkpoint": "sprint13_matchup_model.pt",
        "projection_method": "t-SNE",
        "num_cards": len(embeddings_2d),
        "coordinates": embeddings_2d
    }

@app.get("/api/cards")
def get_cards():
    """Returns the full card library."""
    return cards_library_data

@app.get("/api/famous-decks")
def get_famous_decks():
    """Returns the library of iconic meta / competitive decks."""
    famous_decks_path = PROJECT_ROOT / "artifacts" / "famous_decks.json"
    if famous_decks_path.exists():
        with open(famous_decks_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return []

class CoachRequest(BaseModel):
    message: str = Field(..., description="User question about deck, card feasibility, or counters")
    deck: List[int] = Field(default_factory=list, description="Currently active 8 card IDs in Your Deck")
    evos: List[int] = Field(default_factory=list, description="Active evolution card IDs")

@app.post("/api/coach/chat")
def coach_chat(req: CoachRequest):
    """
    Coach Royale AI Advisor: Zero-cost offline card consultation,
    swap analysis, counter strategies, and deck diagnosis.
    """
    from app.coach import coach_instance
    return coach_instance.answer_query(req.message, req.deck, req.evos)

@app.get("/health")
def health_check():
    return {"status": "ok", "onnx_model_loaded": onnx_session is not None}

# Initialize global state immediately
startup_event()

# Mount static files for the frontend
frontend_dir = PROJECT_ROOT / "frontend"
if frontend_dir.exists():
    app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")


