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
    
    # 1. Load card library (check data/ first, then features/)
    card_lib_path = PROJECT_ROOT / "data" / "card_library.json"
    if not card_lib_path.exists():
        card_lib_path = PROJECT_ROOT / "features" / "card_library.json"
        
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
    knowledge_path = PROJECT_ROOT / "features" / "knowledge" / "card_knowledge.json"
    if knowledge_path.exists():
        with open(knowledge_path, "r", encoding="utf-8") as f:
            card_knowledge_data = json.load(f)
        win_conditions_set = {
            name for name, k in card_knowledge_data.items()
            if k.get("strategic", {}).get("win_condition") is True
        }
        
    # 2. Load ONNX model
    onnx_path = PROJECT_ROOT / "models" / "onnx" / "matchup_model.onnx"
    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX model missing at {onnx_path}. Run scripts/export_onnx.py first.")
    onnx_session = ort.InferenceSession(str(onnx_path))
    
    # 3. Load card embeddings & precompute 2D projection (tied to sprint13_matchup_model.pt)
    import torch
    ckpt_path = PROJECT_ROOT / "models" / "checkpoints" / "sprint13_matchup_model.pt"
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu")
        state_dict = ckpt.get("model_state", ckpt)
        if "encoder.embeddings.weight" in state_dict:
            emb_weights = state_dict["encoder.embeddings.weight"].numpy()
            
            # t-SNE 2D projection
            tsne = TSNE(n_components=2, random_state=42, perplexity=min(15, num_cards-1))
            coords_2d = tsne.fit_transform(emb_weights)
            for i in range(len(coords_2d)):
                cid = idx_to_card.get(i, str(i))
                embeddings_2d[cid] = [float(coords_2d[i, 0]), float(coords_2d[i, 1])]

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
    names = [cards_library_data.get(str(cid), {}).get("name", "") for cid in deck_ids]
    elixirs = [cards_library_data.get(str(cid), {}).get("elixir", 3) for cid in deck_ids if isinstance(cards_library_data.get(str(cid), {}).get("elixir"), (int, float))]
    avg_elixir = round(sum(elixirs) / len(elixirs), 1) if elixirs else 3.0

    spells = [cid for cid in deck_ids if str(cid).startswith("28")]
    troops = [cid for cid in deck_ids if str(cid).startswith("26")]
    buildings = [cid for cid in deck_ids if str(cid).startswith("27")]
    wcs = [n for n in names if n in win_conditions_set]
    threats = [n for n in names if n in SECONDARY_THREATS_SET]
    spirits = [n for n in names if "Spirit" in n]
    
    score = 0.0
    insights = []
    
    # 1. Win conditions & Primary Threats
    if len(wcs) == 0:
        if len(threats) > 0:
            score += 0.4
            insights.append(f"Bridge pressure / counterpush threat archetype ({', '.join(threats[:2])})")
        else:
            score -= 2.8
            insights.append("No win condition or primary threat (cannot deal tower damage)")
    elif len(wcs) >= 3:
        score -= 0.6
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
        
    # 4. Evolution boost (+0.35 logit per active evo)
    evo_boost = len(evos) * 0.35
    score += evo_boost
    if len(evos) > 0:
        insights.append(f"{len(evos)} Evolution slot(s) active (+tactical ability)")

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
    
    p1_arr = np.array([p1_indices], dtype=np.int64)
    p2_arr = np.array([p2_indices], dtype=np.int64)
    td_arr = np.array([[req.trophy_diff]], dtype=np.float32)
    
    outputs = onnx_session.run(None, {
        "p1_deck": p1_arr,
        "p2_deck": p2_arr,
        "trophy_diff": td_arr
    })
    
    raw_prob = float(outputs[0][0][0])
    
    # Evaluate composition and evolutions
    p1_score, p1_comp, p1_insights = evaluate_deck_structure(req.p1_deck, req.p1_evos)
    p2_score, p2_comp, p2_insights = evaluate_deck_structure(req.p2_deck, req.p2_evos)
    
    # Convert raw probability to logit, add macro structural advantage, and sigmoid back
    clamped_prob = max(1e-5, min(1.0 - 1e-5, raw_prob))
    base_logit = np.log(clamped_prob / (1.0 - clamped_prob))
    adjusted_logit = base_logit + (p1_score - p2_score)
    final_prob = float(1.0 / (1.0 + np.exp(-adjusted_logit)))
    
    # Cache intrinsic predictions
    if req.trophy_diff == 0.0:
        meta_deck_cache[key] = final_prob
        
    all_insights = [f"Your Deck: {i}" for i in p1_insights] + [f"Opponent Deck: {i}" for i in p2_insights]
    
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
    famous_decks_path = PROJECT_ROOT / "features" / "famous_decks.json"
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
    from api.coach import coach_instance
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


