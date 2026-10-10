"""
Coach Royale — Intelligent Clash Royale Deck & Strategy Advisor
Zero-cost, fully offline tactical engine grounded in card_knowledge.json
Answers questions about card feasibility, swaps, counters, and deck diagnosis.
"""

import json
import re
from pathlib import Path
from typing import List, Dict, Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent

class ClashRoyaleCoach:
    def __init__(self):
        self.card_library: Dict[str, dict] = {}
        self.card_knowledge: Dict[str, dict] = {}
        self.famous_decks: List[dict] = []
        self._load_data()

    def _load_data(self):
        lib_path = PROJECT_ROOT / "features" / "card_library.json"
        if lib_path.exists():
            with open(lib_path, "r", encoding="utf-8") as f:
                self.card_library = json.load(f)

        knowledge_path = PROJECT_ROOT / "features" / "knowledge" / "card_knowledge.json"
        if knowledge_path.exists():
            with open(knowledge_path, "r", encoding="utf-8") as f:
                self.card_knowledge = json.load(f)

        famous_path = PROJECT_ROOT / "features" / "famous_decks.json"
        if famous_path.exists():
            with open(famous_path, "r", encoding="utf-8") as f:
                self.famous_decks = json.load(f)

        # Build name to card lookup
        self.name_to_card = {}
        for cid, cdata in self.card_library.items():
            norm = self._normalize(cdata["name"])
            self.name_to_card[norm] = cdata

        # Alias map for user friendly search
        self.aliases = {
            "log": "thelog",
            "thelog": "thelog",
            "arrows": "arrows",
            "zap": "zap",
            "fireball": "fireball",
            "poison": "poison",
            "rocket": "rocket",
            "lightning": "lightning",
            "snowball": "giantsnowball",
            "delivery": "royaldelivery",
            "tornado": "tornado",
            "earthquake": "earthquake",
            "eq": "earthquake",
            "freeze": "freeze",
            "rage": "rage",
            "clone": "clone",
            "mirror": "mirror",
            "pekka": "pekka",
            "minipekka": "minipekka",
            "mini-pekka": "minipekka",
            "mk": "megaknight",
            "megaknight": "megaknight",
            "hog": "hogrider",
            "hogrider": "hogrider",
            "rg": "royalgiant",
            "royalgiant": "royalgiant",
            "xbow": "xbow",
            "mortar": "mortar",
            "golem": "golem",
            "egiant": "electrogiant",
            "electrogiant": "electrogiant",
            "lavahound": "lavahound",
            "lava": "lavahound",
            "balloon": "balloon",
            "loon": "balloon",
            "graveyard": "graveyard",
            "sparky": "sparky",
            "drill": "goblindrill",
            "goblindrill": "goblindrill",
            "firecracker": "firecracker",
            "knight": "knight",
            "valk": "valkyrie",
            "valkyrie": "valkyrie",
            "skeletons": "skeletons",
            "bats": "bats",
            "minions": "minions",
            "minionhorde": "minionhorde"
        }

    def _normalize(self, text: str) -> str:
        return re.sub(r"[^a-z0-9]", "", text.lower())

    def _find_card_in_text(self, text: str) -> Optional[dict]:
        norm_text = self._normalize(text)
        
        # Check alias keys sorted by length descending to match multi-word names first
        sorted_aliases = sorted(self.aliases.keys(), key=len, reverse=True)
        for alias in sorted_aliases:
            if alias in norm_text:
                target_key = self.aliases[alias]
                if target_key in self.name_to_card:
                    return self.name_to_card[target_key]

        # Check raw card names
        for norm_name, card in self.name_to_card.items():
            if norm_name in norm_text:
                return card

        return None

    def _get_deck_cards(self, deck_ids: List[int]) -> List[dict]:
        cards = []
        for cid in deck_ids:
            c = self.card_library.get(str(cid))
            if c:
                cards.append(c)
        return cards

    def answer_query(self, message: str, deck_ids: List[int], evos: List[int] = None) -> Dict[str, Any]:
        """
        Main entry point for Coach Royale queries.
        """
        evos = evos or []
        deck_cards = self._get_deck_cards(deck_ids)
        msg_lower = message.lower().strip()

        # Detect mentioned card
        mentioned_card = self._find_card_in_text(message)

        # 1. Card Feasibility / Swap query
        # e.g. "is using arrows feasible", "can I swap zap for arrows", "should I use fireball"
        if any(w in msg_lower for w in ["feasible", "viable", "swap", "replace", "add", "use", "should i", "put", "good in this deck"]):
            if mentioned_card:
                return self._analyze_card_feasibility(mentioned_card, deck_cards)

        # 2. Counter / Defense query
        # e.g. "how do I counter mega knight", "how to defend golem", "how to stop hog rider"
        if any(w in msg_lower for w in ["counter", "defend", "stop", "beat", "kill", "deal with"]):
            if mentioned_card:
                return self._analyze_defense_against(mentioned_card, deck_cards)
            elif any(w in msg_lower for w in ["mega knight", "mk"]):
                mk = self.name_to_card.get("megaknight")
                return self._analyze_defense_against(mk, deck_cards)

        # 3. Deck balance / diagnosis query
        # e.g. "is my deck good", "what is missing", "what is my weakness", "deck balance", "rate my deck"
        if any(w in msg_lower for w in ["weakness", "missing", "balance", "rate", "diagnos", "good", "bad", "analysis", "advice", "help"]):
            return self._diagnose_deck(deck_cards, evos)

        # 4. If a card is mentioned without specific intent, explain its role & fit
        if mentioned_card:
            return self._explain_card_fit(mentioned_card, deck_cards)

        # 5. Default General Strategy Guidance
        return self._general_coach_guidance(deck_cards)

    def _analyze_card_feasibility(self, target_card: dict, deck_cards: List[dict]) -> Dict[str, Any]:
        card_name = target_card["name"]
        elixir = target_card.get("elixir", 3)
        cid = target_card["id"]

        is_already_in_deck = any(c["id"] == cid for c in deck_cards)
        knowledge = self.card_knowledge.get(card_name, {})
        strategic = knowledge.get("strategic", {})
        structural = knowledge.get("structural", {})

        card_type = structural.get("card_type", "TROOP")
        primary_role = strategic.get("primary_role", "SUPPORT")
        has_evo = bool(target_card.get("evolution_icon_url"))

        # Current deck statistics
        spells = [c for c in deck_cards if str(c["id"]).startswith("28")]
        troops = [c for c in deck_cards if str(c["id"]).startswith("26")]
        buildings = [c for c in deck_cards if str(c["id"]).startswith("27")]
        
        current_elixirs = [c.get("elixir", 3) for c in deck_cards if isinstance(c.get("elixir"), (int, float))]
        curr_avg = round(sum(current_elixirs) / len(current_elixirs), 1) if current_elixirs else 0.0

        if is_already_in_deck:
            return {
                "response": (
                    f"### 🛡️ **{card_name} is Already in Your Deck!**\n\n"
                    f"- **Cost**: `{elixir} Elixir` | **Role**: `{primary_role}`\n"
                    f"- It is actively fulfilling your deck's {primary_role.lower().replace('_', ' ')} needs.\n"
                    f"- Current average elixir with {card_name}: **{curr_avg}💧**\n\n"
                    f"💡 *Tip: If you want to optimize it, consider whether you have complementary synergy cards or an evolution slot active!*"
                ),
                "quick_suggestions": [
                    "What is my deck's biggest weakness?",
                    "How do I defend Mega Knight?",
                    "What card should I swap for better defense?"
                ]
            }

        # Analyze feasibility of adding this card
        reasons_pro = []
        reasons_con = []
        suggested_swaps = []
        feasibility_score = "HIGH"

        # Specific spell analysis (e.g. Arrows)
        if str(cid).startswith("28"): # Spell
            existing_spell_names = [c["name"] for c in spells]
            
            if len(spells) >= 3:
                feasibility_score = "MODERATE"
                reasons_con.append(f"Your deck already has {len(spells)} spells ({', '.join(existing_spell_names)}). Adding another will oversaturate your hand.")
                # Recommend swapping an existing spell
                if spells:
                    suggested_swaps.append(f"Swap out **{spells[0]['name']}** for **{card_name}** to maintain spell balance.")
            elif len(spells) == 0:
                feasibility_score = "VERY HIGH"
                reasons_pro.append(f"Your deck currently has ZERO spells. Adding {card_name} provides essential tower finish and swarm control.")
            else:
                feasibility_score = "HIGH"
                reasons_pro.append(f"Complementary spell: {card_name} pairs well with existing spells to cover both ground and air threats.")

            if card_name == "Arrows":
                reasons_pro.append("✨ **Triple-wave splash**: Arrows reliably wipes **Evolution Firecracker, Minion Horde, Goblin Barrel, and Archers** in a huge radius.")
                reasons_pro.append("🛡️ **Anti-Bait value**: Great counter against Log Bait and split-lane swarm decks.")
                if any(c["name"] in ["The Log", "Zap"] for c in spells):
                    small_spell = next(c["name"] for c in spells if c["name"] in ["The Log", "Zap"])
                    new_avg = round(curr_avg + (3 - 2) / 8, 1)
                    reasons_con.append(f"Replaces {small_spell}: Slightly slows cycle ({curr_avg}💧 ➔ {new_avg}💧), but grants broader anti-air range.")
                    suggested_swaps.append(f"Replace **{small_spell}** with **Arrows** if you struggle against Firecracker, Minions, or LavaLoon.")

        elif str(cid).startswith("27"): # Building
            if len(buildings) >= 2:
                feasibility_score = "LOW"
                reasons_con.append("Your deck already has 2 buildings; adding another creates dead defensive draws.")
            else:
                feasibility_score = "HIGH"
                reasons_pro.append(f"{card_name} gives you a solid defensive anchor to pull win conditions like Hog Rider, Giant, and Golem away from your towers.")

        else: # Troop
            win_conditions = [c["name"] for c in deck_cards if self.card_knowledge.get(c["name"], {}).get("strategic", {}).get("win_condition")]
            is_wc = strategic.get("win_condition", False)

            if is_wc:
                if len(win_conditions) >= 2:
                    feasibility_score = "MODERATE"
                    reasons_con.append(f"Your deck already has {len(win_conditions)} win conditions ({', '.join(win_conditions)}). Adding {card_name} may make the deck too heavy.")
                    suggested_swaps.append(f"Swap out **{win_conditions[0]}** for **{card_name}** to keep a focused attack strategy.")
                else:
                    feasibility_score = "HIGH"
                    reasons_pro.append(f"{card_name} provides a dedicated tower-targeting win condition.")

        # Evolution bonus
        if has_evo:
            reasons_pro.append(f"⚡ **Evolution Available**: {card_name} has a powerful Evolution form when placed in Slot 1 or 2!")

        # Format output
        pros_text = "\n".join([f"- ✅ {p}" for p in reasons_pro]) if reasons_pro else "- ✅ Solid individual card stats"
        cons_text = "\n".join([f"- ⚠️ {c}" for c in reasons_con]) if reasons_con else "- ⚠️ Minimal downside"
        swaps_text = "\n".join([f"- 🔄 {s}" for s in suggested_swaps]) if suggested_swaps else f"- 🔄 Replace your least-used support troop with **{card_name}**."

        badge_color = "🟢" if "HIGH" in feasibility_score else "🟡" if "MODERATE" in feasibility_score else "🔴"

        response = (
            f"### {badge_color} **Feasibility Analysis: {card_name}**\n\n"
            f"**Verdict:** `{feasibility_score} FEASIBILITY` | **Cost:** `{elixir}💧` | **Type:** `{card_type}`\n\n"
            f"#### 🎯 Strategic Advantages:\n{pros_text}\n\n"
            f"#### ⚖️ Trade-offs to Consider:\n{cons_text}\n\n"
            f"#### 💡 Recommended Swap:\n{swaps_text}\n"
        )

        return {
            "response": response,
            "quick_suggestions": [
                f"How do I counter Mega Knight with this deck?",
                "What is my deck's biggest weakness?",
                "Suggest another card swap"
            ]
        }

    def _analyze_defense_against(self, target_card: dict, deck_cards: List[dict]) -> Dict[str, Any]:
        threat_name = target_card["name"]
        threat_elixir = target_card.get("elixir", 4)
        
        # Identify player's defensive assets
        tank_killers = []
        mini_tanks = []
        swarm_distractions = []
        buildings = []
        air_defenders = []
        resets = []

        for c in deck_cards:
            name = c["name"]
            cid = c["id"]
            k = self.card_knowledge.get(name, {})
            strat = k.get("strategic", {})
            combat = k.get("combat", {})

            # Tank killer
            if name in ["P.E.K.K.A", "Mini P.E.K.K.A", "Inferno Tower", "Inferno Dragon", "Hunter", "Lumberjack", "Elite Barbarians"]:
                tank_killers.append(name)
            # Mini tank
            if name in ["Knight", "Valkyrie", "Ice Golem", "Dark Prince", "Golden Knight", "Miner"]:
                mini_tanks.append(name)
            # Swarm / Distraction
            if name in ["Skeletons", "Goblins", "Goblin Gang", "Bats", "Guards", "Skeleton Army"]:
                swarm_distractions.append(name)
            # Building
            if str(cid).startswith("27"):
                buildings.append(name)
            # Air defense
            if combat.get("can_attack_air", False):
                air_defenders.append(name)
            # Reset
            if name in ["Zap", "Electro Wizard", "Electro Spirit", "Lightning", "Zappies"]:
                resets.append(name)

        strategy_steps = []

        if threat_name in ["Mega Knight", "P.E.K.K.A", "Golem", "Giant", "Electro Giant"]:
            # Heavy ground tank defense
            strategy_steps.append(f"1. **Never bunch up swarms at the bridge**: {threat_name} thrives on splash or heavy direct hits.")
            
            if buildings:
                strategy_steps.append(f"2. **Plant {buildings[0]} in the center (4-3 plant)**: Pull {threat_name} into range of both princess towers.")
            elif mini_tanks:
                strategy_steps.append(f"2. **Catch him on your side with {mini_tanks[0]}**: Place {mini_tanks[0]} right in front of him after he crosses to tank his swings.")

            if tank_killers:
                strategy_steps.append(f"3. **Deploy {tank_killers[0]} behind him**: Shred his massive HP pool while he is distracted.")
            elif swarm_distractions:
                strategy_steps.append(f"3. **Surround with {swarm_distractions[0]}**: Place swarms around or behind him so his front splash doesn't eliminate all of them at once.")

            if threat_name == "Mega Knight":
                strategy_steps.append("4. **Prevent the Jump**: Spawn troops directly adjacent (melee distance) to cancel his 1000+ damage jump attack!")

        elif threat_name in ["Hog Rider", "Ram Rider", "Battle Ram"]:
            # Fast bridge runner
            if buildings:
                strategy_steps.append(f"1. **Reaction plant {buildings[0]}**: Pull him 3 tiles from the river, completely negating tower hits.")
            if tank_killers:
                strategy_steps.append(f"2. **Drop {tank_killers[0]} at the bridge**: High DPS stops him with at most 1 hit.")
            if resets:
                strategy_steps.append(f"3. **Reset with {resets[0]}**: Resets charge and momentum.")

        elif threat_name in ["Balloon", "Lava Hound"]:
            # Air threats
            if air_defenders:
                strategy_steps.append(f"1. **Position {air_defenders[0]} high**: Target the {threat_name} before it reaches the tower.")
            if buildings:
                strategy_steps.append(f"2. **Distract with {buildings[0]}**: Pull the Balloon to the center.")

        else:
            strategy_steps.append(f"1. Use your cheapest distraction troops to lure {threat_name} into your arena zone.")
            strategy_steps.append("2. Counter-attack immediately with your win condition once defending troops are alive.")

        defense_guide = "\n".join(strategy_steps)
        best_counters = (tank_killers + mini_tanks + buildings + air_defenders)[:3]
        counters_str = ", ".join(f"**{c}**" for c in best_counters) if best_counters else "Balanced kiting and tower support"

        response = (
            f"### 🛡️ **Defense Guide vs. {threat_name} ({threat_elixir}💧)**\n\n"
            f"**Your Best Defensive Tools in this Deck:** {counters_str}\n\n"
            f"#### ⚔️ Tactical Defense Execution:\n{defense_guide}\n\n"
            f"💡 *Elixir Advantage Rule: {threat_name} costs {threat_elixir} elixir. If you stop it using 3-4 elixir, you immediately have an elixir lead to push opposite lane!*"
        )

        return {
            "response": response,
            "quick_suggestions": [
                "Is using Arrows feasible in this deck?",
                "What is my deck's biggest weakness?",
                "How do I counter Hog Rider?"
            ]
        }

    def _diagnose_deck(self, deck_cards: List[dict], evos: List[int]) -> Dict[str, Any]:
        if len(deck_cards) < 8:
            return {
                "response": (
                    f"### ⚠️ **Deck Incomplete ({len(deck_cards)}/8 Cards)**\n\n"
                    f"Please equip all 8 cards in Your Deck before running a full diagnostic audit! "
                    f"You can pick cards from the library below or choose a famous archetype from the dropdown."
                ),
                "quick_suggestions": ["Load Hog 2.6 Cycle", "Load Classic Log Bait", "Load Pekka Bridge Spam"]
            }

        names = [c["name"] for c in deck_cards]
        spells = [c for c in deck_cards if str(c["id"]).startswith("28")]
        troops = [c for c in deck_cards if str(c["id"]).startswith("26")]
        buildings = [c for c in deck_cards if str(c["id"]).startswith("27")]

        wcs = [n for n in names if self.card_knowledge.get(n, {}).get("strategic", {}).get("win_condition")]
        air_counters = [n for n in names if self.card_knowledge.get(n, {}).get("combat", {}).get("can_attack_air")]

        elixirs = [c.get("elixir", 3) for c in deck_cards if isinstance(c.get("elixir"), (int, float))]
        avg_elixir = round(sum(elixirs) / 8, 1)

        strengths = []
        weaknesses = []
        advice = []

        # Win conditions
        if len(wcs) == 0:
            weaknesses.append("🚨 **No Win Condition**: You have no tower-focused card (e.g. Hog, Giant, Goblin Barrel). Dealing tower damage against skilled players will be brutal.")
            advice.append("Add a primary win condition like **Hog Rider**, **Miner**, or **Goblin Barrel**.")
        elif len(wcs) == 1:
            strengths.append(f"✅ **Clear Win Condition**: Focus your push around **{wcs[0]}**.")
        elif len(wcs) == 2:
            strengths.append(f"✅ **Dual Threat**: Strong dual win conditions (**{wcs[0]}** + **{wcs[1]}**).")
        else:
            weaknesses.append(f"⚠️ **Too Heavy on Win Conditions**: Running {len(wcs)} win conditions hurts your defense.")

        # Spell balance
        if len(spells) == 0:
            weaknesses.append("🚨 **Zero Spells**: Vulnerable to low-HP swarms, clone, and missing direct tower finish.")
            advice.append("Include at least one small spell (**The Log**, **Arrows**, or **Zap**).")
        elif len(spells) in [1, 2]:
            strengths.append(f"✅ **Balanced Spell Coverage**: {len(spells)} spell(s) ({', '.join(s['name'] for s in spells)}).")
        elif len(spells) >= 4:
            weaknesses.append(f"⚠️ **Excessive Spells ({len(spells)})**: Leaves too few defensive bodies on the board.")

        # Air defense
        if len(air_counters) < 2:
            weaknesses.append(f"⚠️ **Weak Air Defense**: Only {len(air_counters)} anti-air unit(s). Vulnerable to LavaLoon, Balloon, and Baby Dragon.")
            advice.append("Add a high-DPS air defender like **Musketeer**, **Archers**, or **Mega Minion**.")
        else:
            strengths.append(f"✅ **Reliable Air Defense**: {len(air_counters)} units target air ({', '.join(air_counters[:3])}).")

        # Average Elixir
        if avg_elixir <= 2.9:
            strengths.append(f"⚡ **Fast Cycle ({avg_elixir}💧)**: Out-cycle your opponent's counters in single elixir.")
        elif avg_elixir <= 3.8:
            strengths.append(f"⚖️ **Balanced Elixir ({avg_elixir}💧)**: Solid blend of offense and defense.")
        else:
            weaknesses.append(f"⚠️ **Heavy Elixir ({avg_elixir}💧)**: High risk of getting punished by bridge spam before double elixir.")

        # Evolutions
        active_evos = len(evos)
        if active_evos > 0:
            strengths.append(f"💎 **Active Evolutions**: {active_evos} Evolution slot(s) enabled.")
        else:
            advice.append("Slot 1 & 2 support Evolutions! Check if your first two cards have evolution abilities.")

        report = (
            f"### 📋 **Arena Deck Diagnosis Report**\n\n"
            f"**Average Elixir:** `{avg_elixir}💧` | **Troops:** `{len(troops)}` | **Spells:** `{len(spells)}` | **Buildings:** `{len(buildings)}`\n\n"
            f"#### 🌟 Deck Strengths:\n" + "\n".join(f"- {s}" for s in strengths) + "\n\n"
            f"#### ⚠️ Key Vulnerabilities:\n" + ("\n".join(f"- {w}" for w in weaknesses) if weaknesses else "- None! Highly balanced structure.") + "\n\n"
            f"#### 💡 Coach's Recommendation:\n" + ("\n".join(f"- {a}" for a in advice) if advice else "- Great deck balance! Stick to your elixir trade discipline.")
        )

        return {
            "response": report,
            "quick_suggestions": [
                "Is using Arrows feasible in this deck?",
                "How do I defend Mega Knight?",
                "What is my best counter-attack strategy?"
            ]
        }

    def _explain_card_fit(self, card: dict, deck_cards: List[dict]) -> Dict[str, Any]:
        cname = card["name"]
        elixir = card.get("elixir", "?")
        knowledge = self.card_knowledge.get(cname, {})
        strat = knowledge.get("strategic", {})
        tags = knowledge.get("tags", [])

        in_deck = any(c["id"] == card["id"] for c in deck_cards)
        status_text = "Currently equipped in your deck" if in_deck else "Available to equip"

        response = (
            f"### 🃏 **Card Dossier: {cname} ({elixir}💧)**\n\n"
            f"**Status:** `{status_text}` | **Role:** `{strat.get('primary_role', 'Troop')}`\n\n"
            f"- **Card Tags:** {', '.join(tags[:5]) if tags else 'Standard unit'}\n"
            f"- **Evolution Available:** {'Yes ⚡' if card.get('evolution_icon_url') else 'No'}\n\n"
            f"Ask me: *'Is using {cname} feasible in this deck?'* or *'How do I counter {cname}?'* for detailed tactics!"
        )

        return {
            "response": response,
            "quick_suggestions": [
                f"Is using {cname} feasible in this deck?",
                f"How do I defend against {cname}?",
                "Diagnose my current deck"
            ]
        }

    def _general_coach_guidance(self, deck_cards: List[dict]) -> Dict[str, Any]:
        count = len(deck_cards)
        return {
            "response": (
                f"### 👑 **Greetings, Challenger! I am Coach Royale.**\n\n"
                f"I am actively monitoring your current deck (**{count}/8 cards equipped**).\n\n"
                f"You can ask me questions like:\n"
                f"- 🎯 *'Is using Arrows in this deck feasible?'*\n"
                f"- 🛡️ *'How do I defend Mega Knight or Golem?'*\n"
                f"- ⚖️ *'What is my deck's biggest weakness?'*\n"
                f"- 🔄 *'Can I swap Zap for The Log?'*\n\n"
                f"Tap one of the quick suggestions below or type your question!"
            ),
            "quick_suggestions": [
                "Is using Arrows in this deck feasible?",
                "Diagnose my current deck",
                "How do I defend Mega Knight?",
                "What is my deck's biggest weakness?"
            ]
        }

# Global singleton
coach_instance = ClashRoyaleCoach()
