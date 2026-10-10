"""
Build Famous / Meta Decks Library for Royale Matchup AI
Source: RoyaleAPI Meta Archetypes & Competitive High-Ladder History
Generates: features/famous_decks.json
"""

import json
import os
import re

CARD_LIBRARY_PATH = os.path.join(os.path.dirname(__file__), "..", "features", "card_library.json")
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "..", "features", "famous_decks.json")

def normalize_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())

def main():
    with open(CARD_LIBRARY_PATH, "r", encoding="utf-8") as f:
        card_library = json.load(f)

    # Build lookup map: normalized name -> card object
    norm_to_card = {}
    for cid, cdata in card_library.items():
        norm_to_card[normalize_name(cdata["name"])] = cdata

    # Alias corrections
    aliases = {
        "log": "thelog",
        "delivery": "royaldelivery",
        "pekka": "pekka",
        "minip": "minipekka",
        "snowball": "giantsnowball",
        "eq": "earthquake",
        "rg": "royalgiant",
        "mk": "megaknight"
    }

    def get_card(name_or_alias: str):
        norm = normalize_name(name_or_alias)
        norm = aliases.get(norm, norm)
        card = norm_to_card.get(norm)
        if not card:
            raise ValueError(f"Card not found in library: {name_or_alias} (norm: {norm})")
        return card

    # Raw definitions of iconic Clash Royale decks
    # Note: Put the recommended Evolution cards as the first 1 or 2 items so they land in slot 0 & 1!
    raw_decks = [
        # --- CYCLE DECKS ---
        {
            "id": "hog_2_6_classic",
            "name": "Hog 2.6 Cycle",
            "category": "Cycle",
            "description": "The most legendary fast cycle deck in history. Master defense with Cannon + Musketeer, cycle rapid Hogs.",
            "cards": ["Skeletons", "Cannon", "Hog Rider", "Musketeer", "Ice Golem", "Ice Spirit", "Fireball", "The Log"],
            "evos": ["Skeletons", "Cannon"]
        },
        {
            "id": "hog_eq_firecracker",
            "name": "Hog Earthquake (2.8)",
            "category": "Cycle",
            "description": "Modern top-ladder Hog variant. Earthquake decimates defensive buildings while Firecracker provides chip value.",
            "cards": ["Firecracker", "Knight", "Hog Rider", "Skeletons", "Ice Spirit", "Tesla", "Earthquake", "The Log"],
            "evos": ["Firecracker", "Knight"]
        },
        {
            "id": "xbow_2_9_cycle",
            "name": "2.9 X-Bow Cycle",
            "category": "Siege",
            "description": "High-skill siege lockdown deck. Protect the X-Bow with Tesla, Archers, and precise low-elixir defense.",
            "cards": ["Archers", "Knight", "X-Bow", "Tesla", "Skeletons", "Ice Spirit", "Fireball", "The Log"],
            "evos": ["Archers", "Knight"]
        },
        {
            "id": "ice_bow_rocket",
            "name": "Ice-Bow Rocket 3.5",
            "category": "Siege",
            "description": "Defensive turtle siege deck. Ice Wizard + Tornado provides an unbreakable defense, finishing towers with Rocket.",
            "cards": ["Knight", "Skeletons", "X-Bow", "Tesla", "Ice Wizard", "Tornado", "Rocket", "The Log"],
            "evos": ["Knight", "Skeletons"]
        },
        {
            "id": "miner_poison_control",
            "name": "Miner Poison 3.0",
            "category": "Control",
            "description": "Textbook chip control archetype. Consistent Miner tower damage paired with dense spell coverage.",
            "cards": ["Knight", "Skeletons", "Miner", "Poison", "Goblins", "Ice Spirit", "Tesla", "The Log"],
            "evos": ["Knight", "Skeletons"]
        },
        {
            "id": "goblin_drill_cycle",
            "name": "Goblin Drill 2.8 Cycle",
            "category": "Cycle",
            "description": "Fast tunneling pressure deck with Wall Breakers, cycling Goblin Drills directly onto enemy crown towers.",
            "cards": ["Bomber", "Wall Breakers", "Goblin Drill", "Knight", "Skeletons", "Tesla", "Fire Spirit", "The Log"],
            "evos": ["Bomber", "Wall Breakers"]
        },
        {
            "id": "royal_giant_fisherman",
            "name": "Royal Giant Fisherman 3.0",
            "category": "Cycle",
            "description": "The Fisherman pulls PEKKAs and Mini PEKKAs away from the Royal Giant, clearing a direct path to the tower.",
            "cards": ["Royal Giant", "Hunter", "Fisherman", "Royal Ghost", "Electro Spirit", "Skeletons", "Fireball", "The Log"],
            "evos": ["Royal Giant", "Hunter"]
        },

        # --- BAIT DECKS ---
        {
            "id": "classic_log_bait",
            "name": "Classic Log Bait 3.3",
            "category": "Bait",
            "description": "Forces out The Log with Princess and Goblin Gang, then punishes with Goblin Barrel and Rocket cycles.",
            "cards": ["Knight", "Goblin Barrel", "Princess", "Goblin Gang", "Ice Spirit", "Inferno Tower", "Rocket", "The Log"],
            "evos": ["Knight", "Goblin Barrel"]
        },
        {
            "id": "log_bait_valk_tesla",
            "name": "Log Bait (Valk Tesla 3.1)",
            "category": "Bait",
            "description": "Sturdier Log Bait variant featuring Valkyrie for swarm clearing and Tesla for versatile air/ground defense.",
            "cards": ["Valkyrie", "Goblin Barrel", "Princess", "Goblin Gang", "Ice Spirit", "Tesla", "Rocket", "The Log"],
            "evos": ["Valkyrie", "Goblin Barrel"]
        },
        {
            "id": "recruits_hogs_fireball_bait",
            "name": "Recruits Hogs (Fireball Bait)",
            "category": "Bait",
            "description": "Splits 6 Royal Recruits and Royal Hogs in dual lanes. Baits Fireball with Zappies and Flying Machine.",
            "cards": ["Royal Recruits", "Goblin Cage", "Royal Hogs", "Flying Machine", "Zappies", "Barbarian Barrel", "Arrows", "Electro Spirit"],
            "evos": ["Royal Recruits", "Goblin Cage"]
        },
        {
            "id": "mega_knight_zap_bait",
            "name": "Mega Knight Zap Bait",
            "category": "Bait",
            "description": "Heavy dual-threat bait. Mega Knight crushes ground counterpushes while swarms exhaust small spells.",
            "cards": ["Mega Knight", "Bats", "Goblin Barrel", "Skeleton Barrel", "Miner", "Goblin Gang", "Spear Goblins", "Zap"],
            "evos": ["Mega Knight", "Bats"]
        },
        {
            "id": "mortar_miner_bait",
            "name": "Mortar Miner Bait 3.0",
            "category": "Bait",
            "description": "Versatile siege-bait hybrid. Uses Mortar for long-range chip and defense while Miner distracts enemy troops.",
            "cards": ["Mortar", "Bats", "Miner", "Goblin Gang", "Spear Goblins", "Minion Horde", "Fireball", "The Log"],
            "evos": ["Mortar", "Bats"]
        },

        # --- BRIDGE SPAM DECKS ---
        {
            "id": "pekka_bridge_spam_classic",
            "name": "Pekka Bridge Spam",
            "category": "Bridge Spam",
            "description": "Punishes any opponent overcommitment with instantaneous bridge pressure from Battle Ram, Bandit, and Ghost.",
            "cards": ["Battle Ram", "Zap", "P.E.K.K.A", "Bandit", "Royal Ghost", "Electro Wizard", "Magic Archer", "Poison"],
            "evos": ["Battle Ram", "Zap"]
        },
        {
            "id": "pekka_ram_rider_lightning",
            "name": "Pekka Ram Rider Bolted",
            "category": "Bridge Spam",
            "description": "Ram Rider roots enemy defenders while Lightning obliterates defensive buildings and reset troops.",
            "cards": ["Battle Ram", "Zap", "P.E.K.K.A", "Ram Rider", "Bandit", "Electro Wizard", "Lightning", "Barbarian Barrel"],
            "evos": ["Battle Ram", "Zap"]
        },
        {
            "id": "mega_knight_bridge_spam",
            "name": "Mega Knight Wall Breakers",
            "category": "Bridge Spam",
            "description": "Aggressive bridge pressure archetype. Wall Breakers and Miner force split defenses while Mega Knight anchors counterattacks.",
            "cards": ["Mega Knight", "Wall Breakers", "Bandit", "Royal Ghost", "Miner", "Bats", "Zap", "Electro Wizard"],
            "evos": ["Mega Knight", "Wall Breakers"]
        },

        # --- BEATDOWN DECKS ---
        {
            "id": "golem_night_witch_classic",
            "name": "Golem Beatdown Classic",
            "category": "Beatdown",
            "description": "High-elixir unstoppable push. Absorbs early tower damage to build an overwhelming Golem + Night Witch + Lightning wave.",
            "cards": ["Baby Dragon", "Barbarians", "Golem", "Night Witch", "Mega Minion", "Lumberjack", "Tornado", "Lightning"],
            "evos": ["Barbarians", "Baby Dragon"]
        },
        {
            "id": "lavaloon_classic",
            "name": "LavaLoon Classic 4.1",
            "category": "Beatdown",
            "description": "The quintessential aerial beatdown. Lava Hound tanks for the lethal Balloon while spells clear anti-air units.",
            "cards": ["Barbarians", "Zap", "Lava Hound", "Balloon", "Mega Minion", "Minions", "Tombstone", "Fireball"],
            "evos": ["Barbarians", "Zap"]
        },
        {
            "id": "electro_giant_tornado",
            "name": "Electro Giant Lightning Nado",
            "category": "Beatdown",
            "description": "Electro Giant reflects damage to enemy troops while Tornado pulls defenders into his zap reflection radius.",
            "cards": ["Bomber", "Cannon", "Electro Giant", "Lightning", "Golden Knight", "Baby Dragon", "Barbarian Barrel", "Tornado"],
            "evos": ["Bomber", "Cannon"]
        },
        {
            "id": "giant_graveyard_beatdown",
            "name": "Giant Graveyard Beatdown",
            "category": "Beatdown",
            "description": "Giant tanks tower shots at the bridge while Graveyard spawns swarms of skeletons directly onto the enemy tower.",
            "cards": ["Bats", "Musketeer", "Giant", "Graveyard", "Bowler", "Night Witch", "Arrows", "Giant Snowball"],
            "evos": ["Bats", "Musketeer"]
        },
        {
            "id": "goblin_giant_sparky",
            "name": "Goblin Giant Sparky Rage",
            "category": "Beatdown",
            "description": "High-octane aggression. Sparky blast support behind Goblin Giant, amplified by Rage to wipe towers in seconds.",
            "cards": ["Zap", "Minions", "Goblin Giant", "Sparky", "Mini P.E.K.K.A", "Dark Prince", "Electro Wizard", "Rage"],
            "evos": ["Zap", "Minions"]
        },

        # --- CONTROL & GRAVEYARD DECKS ---
        {
            "id": "splashyard_classic",
            "name": "Splashyard (Graveyard Control)",
            "category": "Control",
            "description": "Top-tier defensive control. Ice Wizard + Baby Dragon + Tornado completely halts pushes, counter-attacking with Graveyard.",
            "cards": ["Knight", "Skeletons", "Graveyard", "Baby Dragon", "Ice Wizard", "Tombstone", "Poison", "Barbarian Barrel"],
            "evos": ["Knight", "Skeletons"]
        },
        {
            "id": "lumberloon_freeze",
            "name": "LumberLoon Freeze 3.9",
            "category": "Control",
            "description": "Surprise burst archetype. Lumberjack dies leaving Rage for the Balloon, while Freeze paralyzes all tower defense.",
            "cards": ["Valkyrie", "Zap", "Lumberjack", "Balloon", "Freeze", "Bowler", "Baby Dragon", "Tornado"],
            "evos": ["Valkyrie", "Zap"]
        }
    ]

    processed_decks = []
    for d in raw_decks:
        cards_objs = []
        for cname in d["cards"]:
            cards_objs.append(get_card(cname))
        
        if len(cards_objs) != 8:
            raise ValueError(f"Deck {d['name']} does not have 8 cards! Found {len(cards_objs)}")

        card_ids = [c["id"] for c in cards_objs]
        card_names = [c["name"] for c in cards_objs]

        # Evos
        evo_ids = []
        for ename in d.get("evos", []):
            try:
                ecard = get_card(ename)
                if ecard["id"] in card_ids:
                    evo_ids.append(ecard["id"])
            except Exception:
                pass
        # Max 2 evo slots
        evo_ids = evo_ids[:2]

        # Calculate average elixir
        elixirs = [c.get("elixir") for c in cards_objs if isinstance(c.get("elixir"), (int, float))]
        avg_elixir = round(sum(elixirs) / len(elixirs), 1) if elixirs else 0.0

        processed_decks.append({
            "id": d["id"],
            "name": d["name"],
            "category": d["category"],
            "avg_elixir": avg_elixir,
            "description": d["description"],
            "card_ids": card_ids,
            "card_names": card_names,
            "evo_ids": evo_ids
        })

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(processed_decks, f, indent=2)

    print(f"Successfully created {len(processed_decks)} famous decks in {OUTPUT_PATH}")

if __name__ == "__main__":
    main()
