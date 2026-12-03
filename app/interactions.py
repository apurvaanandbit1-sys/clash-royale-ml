"""
Antisymmetric Logit-Space Interaction Layer for Clash Royale Matchups.

Normalizes base + evolution cards, computes multi-axis deck pressure vs. defense
scores across all cards, and applies a smooth tanh-capped logit shift:
    counter(A, B) = pressure(A, B) - pressure(B, A)
    shift = MAX_SHIFT * tanh(LAMBDA * counter(A, B) / MAX_SHIFT)
guaranteeing P(A, B) + P(B, A) = 1.0 and P(A, A) = 0.50 by construction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Set, Tuple

EVO_BONUS = 1.20
LAMBDA = 0.56
MAX_SHIFT = 1.25

NAME_ALIASES = {
    "P.E.K.K.A": "P.E.K.K.A.",
    "Mini P.E.K.K.A": "Mini P.E.K.K.A.",
}

# Explicit role weights for core cards; remaining cards are inferred from card_knowledge.json.
AIR_PRESSURE_WEIGHTS = {
    "Lava Hound": 3.2,
    "Balloon": 2.8,
    "Minion Horde": 1.3,
    "Skeleton Barrel": 1.2,
    "Inferno Dragon": 1.1,
    "Electro Dragon": 1.1,
    "Phoenix": 1.1,
    "Flying Machine": 1.0,
    "Skeleton Dragons": 1.0,
    "Baby Dragon": 0.9,
    "Mega Minion": 0.9,
    "Minions": 0.9,
    "Bats": 0.7,
}

ANTI_AIR_WEIGHTS = {
    "Executioner": 2.4,
    "Inferno Tower": 2.3,
    "Tesla": 2.2,
    "Three Musketeers": 2.2,
    "Wizard": 2.0,
    "Archer Queen": 2.0,
    "Hunter": 1.8,
    "Electro Wizard": 1.7,
    "Musketeer": 1.6,
    "Electro Dragon": 1.6,
    "Minion Horde": 1.6,
    "Archers": 1.5,
    "Firecracker": 1.5,
    "Ice Wizard": 1.5,
    "Phoenix": 1.5,
    "Little Prince": 1.5,
    "Dart Goblin": 1.4,
    "Magic Archer": 1.4,
    "Flying Machine": 1.4,
    "Mega Minion": 1.4,
    "Witch": 1.4,
    "Tornado": 1.4,
    "Lightning": 1.4,
    "Baby Dragon": 1.3,
    "Rocket": 1.3,
    "Goblin Hut": 1.3,
    "Minions": 1.2,
    "Furnace": 1.2,
    "Arrows": 1.1,
    "Princess": 1.1,
    "Void": 1.1,
    "Poison": 1.0,
    "Bats": 1.0,
    "Mother Witch": 1.0,
    "Fireball": 0.9,
    "Freeze": 0.8,
    "Zap": 0.4,
    "Giant Snowball": 0.4,
    "Ice Spirit": 0.3,
    "Electro Spirit": 0.3,
}

GROUND_PRESSURE_WEIGHTS = {
    "Golem": 3.2,
    "Electro Giant": 3.0,
    "Royal Giant": 2.5,
    "Goblin Giant": 2.5,
    "Giant": 2.4,
    "X-Bow": 2.4,
    "Hog Rider": 2.2,
    "Ram Rider": 2.2,
    "Royal Hogs": 2.2,
    "Graveyard": 2.2,
    "Elixir Golem": 2.2,
    "Mega Knight": 2.0,
    "Mortar": 2.0,
    "Battle Ram": 1.8,
    "Goblin Drill": 1.8,
    "Royal Recruits": 1.8,
    "Wall Breakers": 1.6,
    "Miner": 1.2,
}

GROUND_DEFENSE_WEIGHTS = {
    "P.E.K.K.A.": 3.0,
    "Inferno Tower": 2.6,
    "Mini P.E.K.K.A.": 2.3,
    "Inferno Dragon": 2.2,
    "Mighty Miner": 2.2,
    "Barbarians": 2.1,
    "Elite Barbarians": 2.1,
    "Tesla": 2.0,
    "Cannon": 2.0,
    "Bomb Tower": 2.0,
    "Goblin Cage": 2.0,
    "Hunter": 1.9,
    "Tombstone": 1.8,
    "Sparky": 1.8,
    "Fisherman": 1.7,
    "Prince": 1.6,
    "Barbarian Hut": 1.6,
    "Lumberjack": 1.5,
    "Skeleton Army": 1.5,
    "Mega Knight": 1.5,
    "Guards": 1.4,
    "Bowler": 1.4,
    "Earthquake": 1.4,
    "Goblin Hut": 1.3,
    "Zappies": 1.2,
    "Valkyrie": 1.2,
    "Poison": 1.2,
    "Goblin Gang": 1.1,
    "Knight": 1.0,
    "Lightning": 1.0,
    "Rocket": 1.0,
}

HEAVY_BEATDOWN_CARDS = {"Golem", "Electro Giant", "Giant", "Royal Giant", "Goblin Giant", "Lava Hound"}
TANK_KILLER_CARDS = {"P.E.K.K.A.", "Mini P.E.K.K.A.", "Inferno Tower", "Inferno Dragon", "Mighty Miner"}

SWARM_PRESSURE_WEIGHTS = {
    "Goblin Barrel": 2.4,
    "Skeleton Army": 2.0,
    "Minion Horde": 2.0,
    "Graveyard": 2.0,
    "Goblin Gang": 1.8,
    "Three Musketeers": 1.8,
    "Princess": 1.6,
    "Royal Hogs": 1.6,
    "Dart Goblin": 1.5,
    "Skeleton Barrel": 1.5,
    "Night Witch": 1.2,
    "Witch": 1.2,
    "Bats": 1.0,
    "Clone": 1.0,
    "Skeletons": 0.5,
}

SWARM_DEFENSE_WEIGHTS = {
    "The Log": 2.2,
    "Arrows": 2.2,
    "Barbarian Barrel": 2.0,
    "Mother Witch": 2.0,
    "Executioner": 1.9,
    "Royal Delivery": 1.8,
    "Poison": 1.8,
    "Valkyrie": 1.8,
    "Bowler": 1.8,
    "Zap": 1.7,
    "Giant Snowball": 1.7,
    "Tornado": 1.7,
    "Wizard": 1.7,
    "Bomber": 1.6,
    "Baby Dragon": 1.5,
    "Ice Wizard": 1.5,
    "Mega Knight": 1.5,
    "Dark Prince": 1.4,
    "Fireball": 1.3,
    "Magic Archer": 1.2,
    "Firecracker": 1.2,
    "Electro Spirit": 1.1,
    "Fire Spirit": 1.0,
}

INFERNO_CHARGE_WEIGHTS = {
    "Sparky": 2.6,
    "Inferno Tower": 2.2,
    "Inferno Dragon": 2.2,
    "Mighty Miner": 1.8,
}

RESET_STUN_WEIGHTS = {
    "Electro Wizard": 2.3,
    "Lightning": 2.2,
    "Zap": 2.0,
    "Electro Dragon": 2.0,
    "Zappies": 1.8,
    "Electro Spirit": 1.5,
    "Freeze": 1.4,
    "Ice Spirit": 0.8,
    "Tornado": 0.6,
}


@dataclass
class NormalizedCard:
    canonical_id: str
    canonical_name: str
    is_evo: bool
    weight: float
    knowledge: Dict[str, Any]


def normalize_card_name(raw_name: str) -> Tuple[str, bool]:
    """Strips Evolution prefixes and normalizes legacy card names."""
    name = raw_name.strip()
    is_evo = False
    for prefix in ("Evo ", "Evolution ", "Evolved "):
        if name.startswith(prefix):
            name = name[len(prefix):].strip()
            is_evo = True
            break
    name = NAME_ALIASES.get(name, name)
    return name, is_evo


def normalize_deck(
    deck_ids: List[int],
    evo_ids: List[int],
    card_library: Dict[str, dict],
    card_knowledge: Dict[str, dict],
) -> List[NormalizedCard]:
    """Maps submitted card IDs and evolution slots to canonical cards + EVO_BONUS."""
    evo_set: Set[str] = {str(eid) for eid in evo_ids}
    normalized: List[NormalizedCard] = []

    for cid in deck_ids:
        cid_str = str(cid)
        entry = card_library.get(cid_str, {})
        raw_name = entry.get("name", f"Card_{cid_str}")
        canon_name, name_was_evo = normalize_card_name(raw_name)
        is_evo = (cid_str in evo_set) or name_was_evo
        knowledge = card_knowledge.get(canon_name) or card_knowledge.get(raw_name) or {}
        normalized.append(
            NormalizedCard(
                canonical_id=cid_str,
                canonical_name=canon_name,
                is_evo=is_evo,
                weight=EVO_BONUS if is_evo else 1.0,
                knowledge=knowledge,
            )
        )
    return normalized


def _infer_card_axes(card: NormalizedCard) -> Dict[str, float]:
    """Computes role scores for a card using explicit weights + card_knowledge fallback."""
    name = card.canonical_name
    kn = card.knowledge
    structural = kn.get("structural", {})
    combat = kn.get("combat", {})
    strategic = kn.get("strategic", {})

    air_p = AIR_PRESSURE_WEIGHTS.get(name)
    if air_p is None:
        air_p = 0.8 if structural.get("movement_type") == "AIR" else 0.0

    anti_air = ANTI_AIR_WEIGHTS.get(name)
    if anti_air is None:
        anti_air = 1.2 if combat.get("can_attack_air") else 0.0

    ground_p = GROUND_PRESSURE_WEIGHTS.get(name)
    if ground_p is None:
        is_win_con = strategic.get("win_condition") is True
        ground_p = 1.8 if (is_win_con and structural.get("movement_type") != "AIR") else 0.0

    ground_d = GROUND_DEFENSE_WEIGHTS.get(name)
    if ground_d is None:
        if structural.get("card_type") == "BUILDING":
            ground_d = 1.5
        elif combat.get("dps_level") in ("HIGH", "VERY_HIGH") and structural.get("card_type") == "TROOP":
            ground_d = 1.2
        else:
            ground_d = 0.0

    swarm_p = SWARM_PRESSURE_WEIGHTS.get(name, 0.0)
    swarm_d = SWARM_DEFENSE_WEIGHTS.get(name)
    if swarm_d is None:
        swarm_d = 1.1 if combat.get("splash_damage") else 0.0

    inferno_p = INFERNO_CHARGE_WEIGHTS.get(name)
    if inferno_p is None:
        inferno_p = 0.8 if combat.get("charge") else 0.0

    reset_d = RESET_STUN_WEIGHTS.get(name)
    if reset_d is None:
        reset_d = 1.2 if combat.get("reset") else 0.0

    w = card.weight
    return {
        "air_pressure": air_p * w,
        "anti_air": anti_air * w,
        "ground_pressure": ground_p * w,
        "ground_defense": ground_d * w,
        "swarm_pressure": swarm_p * w,
        "swarm_defense": swarm_d * w,
        "inferno_pressure": inferno_p * w,
        "reset_defense": reset_d * w,
        "heavy_beatdown": (1.0 * w) if name in HEAVY_BEATDOWN_CARDS else 0.0,
        "tank_killer": (1.0 * w) if name in TANK_KILLER_CARDS else 0.0,
    }


def _aggregate_axes(cards: List[NormalizedCard]) -> Dict[str, float]:
    totals = {
        "air_pressure": 0.0,
        "anti_air": 0.0,
        "ground_pressure": 0.0,
        "ground_defense": 0.0,
        "swarm_pressure": 0.0,
        "swarm_defense": 0.0,
        "inferno_pressure": 0.0,
        "reset_defense": 0.0,
        "heavy_beatdown": 0.0,
        "tank_killer": 0.0,
    }
    for card in cards:
        axes = _infer_card_axes(card)
        for k, v in axes.items():
            totals[k] += v
    return totals


def _directional_pressure(att: Dict[str, float], dfn: Dict[str, float]) -> Dict[str, float]:
    """Computes how much Deck A's offensive axes overwhelm Deck B's corresponding defenses."""
    air = max(0.0, att["air_pressure"] - 1.10 * dfn["anti_air"]) * min(1.0, att["air_pressure"] / 3.0)
    ground = max(0.0, att["ground_pressure"] - 0.85 * dfn["ground_defense"]) * min(1.0, att["ground_pressure"] / 2.5) * 0.65
    swarm = max(0.0, att["swarm_pressure"] - 1.05 * dfn["swarm_defense"]) * min(1.0, att["swarm_pressure"] / 2.5) * 0.50
    tank_kill_edge = min(dfn["heavy_beatdown"], 2.0) * min(att["tank_killer"], 2.0) * 0.75
    reset_edge = min(dfn["inferno_pressure"], 2.5) * min(att["reset_defense"], 2.5) * 0.25

    return {
        "air": air,
        "ground": ground,
        "swarm": swarm,
        "tank_killer": tank_kill_edge,
        "reset": reset_edge,
    }


def compute_antisymmetric_interaction(
    p1_deck: List[int],
    p2_deck: List[int],
    p1_evos: List[int],
    p2_evos: List[int],
    card_library: Dict[str, dict],
    card_knowledge: Dict[str, dict],
) -> Tuple[float, float, List[str]]:
    """
    Returns (counter_ab, tanh_shift, top_reasons) where:
      - counter(A, B) = -counter(B, A) strictly
      - shift = MAX_SHIFT * tanh(LAMBDA * counter(A, B) / MAX_SHIFT)
    """
    c1 = normalize_deck(p1_deck, p1_evos, card_library, card_knowledge)
    c2 = normalize_deck(p2_deck, p2_evos, card_library, card_knowledge)

    a1 = _aggregate_axes(c1)
    a2 = _aggregate_axes(c2)

    p_12 = _directional_pressure(a1, a2)
    p_21 = _directional_pressure(a2, a1)

    total_12 = sum(p_12.values())
    total_21 = sum(p_21.values())
    counter_ab = total_12 - total_21
    shift = MAX_SHIFT * math.tanh((LAMBDA * counter_ab) / MAX_SHIFT)

    # Generate top 2-3 human-readable reasons ordered by magnitude
    reasons_with_mag: List[Tuple[float, str]] = []

    air_net = p_12["air"] - p_21["air"]
    if abs(air_net) >= 0.35:
        if air_net > 0:
            air_names = [c.canonical_name for c in c1 if AIR_PRESSURE_WEIGHTS.get(c.canonical_name, 0) >= 1.0][:2]
            anti_names = [c.canonical_name for c in c2 if ANTI_AIR_WEIGHTS.get(c.canonical_name, 0) >= 1.2][:2]
            reasons_with_mag.append((
                abs(air_net),
                f"Air pressure ({', '.join(air_names) or 'air units'}) outpaces opponent's anti-air ({', '.join(anti_names) or 'limited air defense'})",
            ))
        else:
            air_names = [c.canonical_name for c in c2 if AIR_PRESSURE_WEIGHTS.get(c.canonical_name, 0) >= 1.0][:2]
            anti_names = [c.canonical_name for c in c1 if ANTI_AIR_WEIGHTS.get(c.canonical_name, 0) >= 1.2][:2]
            reasons_with_mag.append((
                abs(air_net),
                f"Opponent's air pressure ({', '.join(air_names) or 'air units'}) strains your anti-air ({', '.join(anti_names) or 'limited air defense'})",
            ))

    tk_net = p_12["tank_killer"] - p_21["tank_killer"]
    if abs(tk_net) >= 0.35:
        if tk_net > 0:
            tk_names = [c.canonical_name for c in c1 if c.canonical_name in TANK_KILLER_CARDS][:2]
            bt_names = [c.canonical_name for c in c2 if c.canonical_name in HEAVY_BEATDOWN_CARDS][:2]
            reasons_with_mag.append((
                abs(tk_net),
                f"Tank-killer advantage ({', '.join(tk_names)}) shuts down opponent's heavy beatdown ({', '.join(bt_names)})",
            ))
        else:
            tk_names = [c.canonical_name for c in c2 if c.canonical_name in TANK_KILLER_CARDS][:2]
            bt_names = [c.canonical_name for c in c1 if c.canonical_name in HEAVY_BEATDOWN_CARDS][:2]
            reasons_with_mag.append((
                abs(tk_net),
                f"Opponent's tank-killers ({', '.join(tk_names)}) counter your heavy beatdown ({', '.join(bt_names)})",
            ))

    ground_net = p_12["ground"] - p_21["ground"]
    if abs(ground_net) >= 0.35:
        if ground_net > 0:
            reasons_with_mag.append((abs(ground_net), "Ground win-condition pressure breaks through opponent's building/ground defense"))
        else:
            reasons_with_mag.append((abs(ground_net), "Opponent's ground pressure tests your defensive buildings and tank-killers"))

    swarm_net = p_12["swarm"] - p_21["swarm"]
    if abs(swarm_net) >= 0.35:
        if swarm_net > 0:
            reasons_with_mag.append((abs(swarm_net), "Swarm/spell-bait pressure stretches opponent's small spells and splash"))
        else:
            reasons_with_mag.append((abs(swarm_net), "Opponent's swarm/bait threats outnumber your cheap spell and splash answers"))

    reset_net = p_12["reset"] - p_21["reset"]
    if abs(reset_net) >= 0.35:
        if reset_net > 0:
            reasons_with_mag.append((abs(reset_net), "Reset/stun tools disrupt opponent's charge or Inferno units"))
        else:
            reasons_with_mag.append((abs(reset_net), "Opponent's reset/stun tools interrupt your Inferno or charge units"))

    reasons_with_mag.sort(key=lambda x: x[0], reverse=True)
    top_reasons = [text for _, text in reasons_with_mag[:3]]
    return counter_ab, shift, top_reasons
