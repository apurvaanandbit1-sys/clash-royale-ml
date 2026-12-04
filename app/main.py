import json
import os
from datetime import datetime, timezone
import numpy as np
import onnxruntime as ort
from pathlib import Path
from typing import List, Dict, Optional, Any
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from app.auth import limiter, router as auth_router
from app.database import get_db, init_db
from app.interactions import compute_antisymmetric_interaction, normalize_deck
from app.supercell_client import (
    fetch_player_battles,
    fetch_player_profile,
    get_last_fallback_reason,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

app = FastAPI(
    title="Clash Royale Intrinsic Matchup Predictor API",
    description="Production API for Clash Royale deck matchup prediction and card embedding analysis.",
    version="1.0.0"
)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
app.include_router(auth_router)

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; "
        "script-src 'self' https://cdn.tailwindcss.com; "
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com https://cdnjs.cloudflare.com; "
        "font-src 'self' https://fonts.gstatic.com https://cdnjs.cloudflare.com; "
        "img-src 'self' data: https:; "
        "connect-src 'self'"
    )
    return response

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
    
    # 3. Load card embeddings & precompute 2D projection (optional if torch & sklearn installed)
    ckpt_path = PROJECT_ROOT / "artifacts" / "matchup_model.pt"
    if ckpt_path.exists():
        try:
            import torch
            from sklearn.manifold import TSNE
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

    # 5. Initialize SQLite operational database
    init_db()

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

def _predict_matchup_details(
    p1_deck: List[int],
    p2_deck: List[int],
    p1_evos: List[int],
    p2_evos: List[int],
    trophy_diff: float = 0.0,
) -> tuple[float, Dict[str, Any], Dict[str, Any], List[str]]:
    """Runs the 5-input Evo-aware ONNX model + antisymmetric logit-space interaction layer."""
    p1_indices = [card_to_idx.get(str(c), 0) for c in p1_deck]
    p2_indices = [card_to_idx.get(str(c), 0) for c in p2_deck]
    p1_evo_set = {str(e) for e in p1_evos}
    p2_evo_set = {str(e) for e in p2_evos}
    p1_evo_mask = [1 if str(c) in p1_evo_set else 0 for c in p1_deck]
    p2_evo_mask = [1 if str(c) in p2_evo_set else 0 for c in p2_deck]

    p1_arr = np.array([p1_indices], dtype=np.int64)
    p2_arr = np.array([p2_indices], dtype=np.int64)
    td_arr = np.array([[trophy_diff]], dtype=np.float32)
    e1_arr = np.array([p1_evo_mask], dtype=np.int64)
    e2_arr = np.array([p2_evo_mask], dtype=np.int64)

    ort_input_names = {inp.name for inp in onnx_session.get_inputs()}

    def _run_onnx(d1, d2, td, ev1, ev2) -> float:
        feed = {"p1_deck": d1, "p2_deck": d2, "trophy_diff": td}
        if "p1_evo_mask" in ort_input_names:
            feed["p1_evo_mask"] = ev1
            feed["p2_evo_mask"] = ev2
        return float(onnx_session.run(None, feed)[0][0][0])

    raw_ab = _run_onnx(p1_arr, p2_arr, td_arr, e1_arr, e2_arr)
    raw_ba = _run_onnx(p2_arr, p1_arr, -td_arr, e2_arr, e1_arr)

    def _to_logit(p: float) -> float:
        clamped = max(1e-5, min(1.0 - 1e-5, p))
        return float(np.log(clamped / (1.0 - clamped)))

    z_model = 0.5 * (_to_logit(raw_ab) - _to_logit(raw_ba))

    _counter_ab, interaction_shift, counter_reasons = compute_antisymmetric_interaction(
        p1_deck, p2_deck, p1_evos, p2_evos, cards_library_data, card_knowledge_data
    )
    p1_score, p1_comp, p1_insights = evaluate_deck_structure(p1_deck, p1_evos)
    p2_score, p2_comp, p2_insights = evaluate_deck_structure(p2_deck, p2_evos)

    adjusted_logit = z_model + interaction_shift + (p1_score - p2_score)
    final_prob = float(1.0 / (1.0 + np.exp(-adjusted_logit)))

    all_insights = (
        counter_reasons
        + [f"Your Deck: {i}" for i in p1_insights]
        + [f"Opponent Deck: {i}" for i in p2_insights]
    )
    return final_prob, p1_comp, p2_comp, all_insights


@app.post("/predict", response_model=PredictResponse)
def predict_matchup(req: PredictRequest):
    if len(req.p1_deck) != 8 or len(req.p2_deck) != 8:
        raise HTTPException(status_code=400, detail="Decks must contain exactly 8 card IDs.")
        
    key = deck_key(req.p1_deck, req.p2_deck, req.p1_evos, req.p2_evos)
    if key in meta_deck_cache and req.trophy_diff == 0.0:
        prob = meta_deck_cache[key]
        _p1_score, p1_comp, p1_insights = evaluate_deck_structure(req.p1_deck, req.p1_evos)
        _p2_score, p2_comp, p2_insights = evaluate_deck_structure(req.p2_deck, req.p2_evos)
        all_insights = [f"Player: {i}" for i in p1_insights] + [f"Opponent: {i}" for i in p2_insights]
        return PredictResponse(
            win_probability=prob,
            categorical_band=get_categorical_band(prob),
            cached=True,
            p1_composition=p1_comp,
            p2_composition=p2_comp,
            insights=all_insights
        )

    final_prob, p1_comp, p2_comp, all_insights = _predict_matchup_details(
        req.p1_deck, req.p2_deck, req.p1_evos, req.p2_evos, req.trophy_diff
    )

    if req.trophy_diff == 0.0:
        meta_deck_cache[key] = final_prob
    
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
    loaded = onnx_session is not None
    default_mode = "live" if os.getenv("CR_API_KEY", "").strip() else "sample"
    return {
        "status": "ok",
        "onnx_model_loaded": loaded,
        "model_loaded": loaded,
        "default_source_mode": default_mode,
        "last_fallback_reason": get_last_fallback_reason(),
    }


COMPETITIVE_1V1_MODES = {"PvP", "pathOfLegend", "trail", "tournament"}


def _avg_normalized_level(cards: List[Dict[str, Any]]) -> Optional[float]:
    lvls = []
    for c in cards:
        if "level" in c:
            max_lvl = c.get("maxLevel", 14)
            lvls.append(14 - (max_lvl - c["level"]))
    return (sum(lvls) / len(lvls)) if lvls else None


@app.get("/api/player/{tag}")
def get_player_profile(tag: str):
    try:
        profile, norm_tag, source, fetched_at, age_seconds = fetch_player_profile(tag)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    mapped_deck = []
    for c in profile.get("currentDeck", []):
        cid_str = str(c.get("id", ""))
        lib_entry = cards_library_data.get(cid_str, {})
        mapped_deck.append({
            "id": c.get("id"),
            "name": lib_entry.get("name", c.get("name")),
            "elixir": lib_entry.get("elixir", c.get("elixirCost")),
            "rarity": lib_entry.get("rarity"),
            "icon": lib_entry.get("icon") or c.get("iconUrls", {}).get("medium"),
            "is_evo": c.get("evolutionLevel", 0) > 0,
        })

    return {
        "name": profile.get("name"),
        "tag": norm_tag,
        "trophies": profile.get("trophies", 0),
        "bestTrophies": profile.get("bestTrophies", 0),
        "wins": profile.get("wins", 0),
        "losses": profile.get("losses", 0),
        "clan": profile.get("clan"),
        "currentDeck": mapped_deck,
        "source": source,
        "fetched_at": fetched_at,
        "age_seconds": age_seconds,
    }


@app.get("/api/player/{tag}/battles")
def get_player_battles(tag: str):
    try:
        raw_battles, norm_tag, source, fetched_at, age_seconds = fetch_player_battles(tag)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    audited_battles = []
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    should_persist = source != "sample"

    conn = None
    if should_persist:
        init_db()
        conn = get_db()

    try:
        for b in raw_battles:
            mode = b.get("type", "")
            team = b.get("team", [])
            opponent = b.get("opponent", [])
            if mode not in COMPETITIVE_1V1_MODES or len(team) != 1 or len(opponent) != 1:
                continue

            p1_cards = team[0].get("cards", [])
            p2_cards = opponent[0].get("cards", [])
            if len(p1_cards) != 8 or len(p2_cards) != 8:
                continue

            p1_ids = [int(c["id"]) for c in p1_cards]
            p2_ids = [int(c["id"]) for c in p2_cards]
            p1_evos = [int(c["id"]) for c in p1_cards if c.get("evolutionLevel", 0) > 0]
            p2_evos = [int(c["id"]) for c in p2_cards if c.get("evolutionLevel", 0) > 0]

            p1_avg_lvl = _avg_normalized_level(p1_cards)
            p2_avg_lvl = _avg_normalized_level(p2_cards)
            level_gap = (
                round(abs(p1_avg_lvl - p2_avg_lvl), 3)
                if (p1_avg_lvl is not None and p2_avg_lvl is not None)
                else None
            )

            prob, _p1_comp, _p2_comp, insights = _predict_matchup_details(
                p1_ids, p2_ids, p1_evos, p2_evos, trophy_diff=0.0
            )
            p_crowns = team[0].get("crowns", 0)
            o_crowns = opponent[0].get("crowns", 0)
            result = "win" if p_crowns > o_crowns else ("loss" if p_crowns < o_crowns else "draw")
            battle_time = b.get("battleTime", "")

            if result == "win":
                verdict_tag = "UPSET_WIN" if prob < 0.42 else "EXPECTED_WIN"
            elif result == "loss":
                verdict_tag = "TOUGH_LOSS" if prob > 0.58 else "EXPECTED_LOSS"
            else:
                verdict_tag = "DRAW"

            if should_persist and conn is not None:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO battle_audits (
                        player_tag, battle_time, game_mode, result,
                        player_deck_json, opponent_deck_json,
                        predicted_win_prob, level_gap, model_version, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        norm_tag,
                        battle_time,
                        mode,
                        result,
                        json.dumps(p1_ids),
                        json.dumps(p2_ids),
                        prob,
                        level_gap,
                        "v1.1-dl3-hybrid",
                        now_iso,
                    ),
                )

            audited_battles.append({
                "battle_time": battle_time,
                "game_mode": mode,
                "result": result,
                "player_crowns": p_crowns,
                "opponent_crowns": o_crowns,
                "player_deck": p1_ids,
                "opponent_deck": p2_ids,
                "player_evos": p1_evos,
                "opponent_evos": p2_evos,
                "level_gap": level_gap,
                "predicted_win_prob": round(prob, 4),
                "categorical_band": get_categorical_band(prob),
                "verdict_tag": verdict_tag,
                "top_insight": insights[0] if insights else "",
            })
        if conn is not None:
            conn.commit()
    finally:
        if conn is not None:
            conn.close()

    n = len(audited_battles)
    wins = sum(1 for x in audited_battles if x["result"] == "win")
    losses = sum(1 for x in audited_battles if x["result"] == "loss")
    actual_wr = round(wins / n, 4) if n else 0.0
    expected_wr = round(sum(x["predicted_win_prob"] for x in audited_battles) / n, 4) if n else 0.0
    upset_wins = sum(1 for x in audited_battles if x["result"] == "win" and x["predicted_win_prob"] < 0.42)
    tough_losses = sum(1 for x in audited_battles if x["result"] == "loss" and x["predicted_win_prob"] > 0.58)

    return {
        "player_tag": norm_tag,
        "source": source,
        "fetched_at": fetched_at,
        "age_seconds": age_seconds,
        "assumption_note": "Skill-neutral & equal-level deck matchup estimate",
        "matches_analyzed": n,
        "wins": wins,
        "losses": losses,
        "actual_win_rate": actual_wr,
        "expected_win_rate": expected_wr,
        "upset_wins": upset_wins,
        "tough_losses": tough_losses,
        "battles": audited_battles,
    }


@app.get("/api/calibration")
def get_live_calibration(level_matched_only: bool = Query(False)):
    init_db()
    conn = get_db()
    try:
        sql = "SELECT result, predicted_win_prob FROM battle_audits WHERE result IN ('win', 'loss')"
        if level_matched_only:
            sql += " AND (level_gap IS NULL OR level_gap <= 1.5)"
        rows = conn.execute(sql).fetchall()
    finally:
        conn.close()

    total = len(rows)
    if total == 0:
        return {
            "total_audited_battles": 0,
            "level_matched_only": level_matched_only,
            "overall_brier_score": None,
            "overall_accuracy": None,
            "bins": [
                {"bin_label": "[0.3-0.4]", "count": 0, "mean_predicted": None, "empirical_win_rate": None},
                {"bin_label": "[0.4-0.5]", "count": 0, "mean_predicted": None, "empirical_win_rate": None},
                {"bin_label": "[0.5-0.6]", "count": 0, "mean_predicted": None, "empirical_win_rate": None},
                {"bin_label": "[0.6-0.7]", "count": 0, "mean_predicted": None, "empirical_win_rate": None},
                {"bin_label": "[0.7-0.8]", "count": 0, "mean_predicted": None, "empirical_win_rate": None},
            ],
        }

    probs = [float(r["predicted_win_prob"]) for r in rows]
    targets = [1.0 if r["result"] == "win" else 0.0 for r in rows]
    brier = sum((p - y) ** 2 for p, y in zip(probs, targets)) / total
    acc = sum(1 for p, y in zip(probs, targets) if (p >= 0.5) == (y == 1.0)) / total

    bin_defs = [
        (0.3, 0.4, "[0.3-0.4]", False),
        (0.4, 0.5, "[0.4-0.5]", False),
        (0.5, 0.6, "[0.5-0.6]", False),
        (0.6, 0.7, "[0.6-0.7]", False),
        (0.7, 0.8, "[0.7-0.8]", True),
    ]
    bins_out = []
    for lo, hi, label, include_hi in bin_defs:
        idx_list = [
            i for i, p in enumerate(probs)
            if (lo <= p <= hi if include_hi else lo <= p < hi)
        ]
        cnt = len(idx_list)
        bins_out.append({
            "bin_label": label,
            "count": cnt,
            "mean_predicted": round(sum(probs[i] for i in idx_list) / cnt, 4) if cnt else None,
            "empirical_win_rate": round(sum(targets[i] for i in idx_list) / cnt, 4) if cnt else None,
        })

    return {
        "total_audited_battles": total,
        "level_matched_only": level_matched_only,
        "overall_brier_score": round(brier, 4),
        "overall_accuracy": round(acc, 4),
        "bins": bins_out,
    }

# Initialize global state immediately
startup_event()

# Mount static files for the frontend
frontend_dir = PROJECT_ROOT / "frontend"
if frontend_dir.exists():
    app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")


