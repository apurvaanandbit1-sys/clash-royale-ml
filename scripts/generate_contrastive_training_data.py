"""
Generate Contrastive / Hard-Negative Training Data for Clash Royale Model Retraining
Generates synthetic clear-winner matchups (meme decks, all-spell decks, spirit spam,
0-troop troll decks, hard counters) and merges with matches_with_features.parquet.

Output: data/augmented_training_dataset.parquet
"""

import json
import random
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def main():
    print("=" * 60)
    print("  GENERATING CONTRASTIVE / HARD-NEGATIVE RETRAINING DATA")
    print("=" * 60)

    # 1. Load card library and card knowledge
    with open(PROJECT_ROOT / "features" / "card_library.json", "r", encoding="utf-8") as f:
        card_lib = json.load(f)

    with open(PROJECT_ROOT / "features" / "knowledge" / "card_knowledge.json", "r", encoding="utf-8") as f:
        card_knowledge = json.load(f)

    with open(PROJECT_ROOT / "features" / "famous_decks.json", "r", encoding="utf-8") as f:
        famous_decks = json.load(f)

    # Card categories
    spells = [c["id"] for c in card_lib.values() if str(c["id"]).startswith("28")]
    buildings = [c["id"] for c in card_lib.values() if str(c["id"]).startswith("27")]
    troops = [c["id"] for c in card_lib.values() if str(c["id"]).startswith("26")]
    
    spirits = [c["id"] for c in card_lib.values() if "Spirit" in c["name"]]
    cheap_swarms = [c["id"] for c in card_lib.values() if c["name"] in ["Skeletons", "Goblins", "Spear Goblins", "Bats", "Goblin Gang", "Skeleton Army", "Fire Spirit", "Ice Spirit", "Electro Spirit", "Heal Spirit"]]

    win_condition_ids = [
        c["id"] for c in card_lib.values()
        if card_knowledge.get(c["name"], {}).get("strategic", {}).get("win_condition") is True
        or c["name"] in ["P.E.K.K.A", "Mega Knight", "Bandit", "Royal Ghost"]
    ]

    # Real viable decks pool
    real_decks = [d["card_ids"] for d in famous_decks]

    new_rows = []
    num_samples_per_category = 2500

    print(f"Generating {num_samples_per_category * 4 * 2} synthetic constraint matches...")

    # -------------------------------------------------------------
    # Category 1: Real Deck vs. 3+ Spirits / Ultra-low Elixir Meme Deck
    # -------------------------------------------------------------
    for _ in range(num_samples_per_category):
        real_d = random.choice(real_decks)
        
        # Meme deck: 3-4 spirits + cheap goblins/swarms + small spell
        selected_spirits = random.sample(spirits, min(len(spirits), random.randint(3, 4)))
        remaining_count = 8 - len(selected_spirits)
        selected_other = random.sample(cheap_swarms + spells[:4], remaining_count)
        meme_d = selected_spirits + selected_other
        random.shuffle(meme_d)

        # Pair 1: Real Deck (P1) vs Meme Deck (P2) -> Win = 1
        new_rows.append({
            "player_deck": json.dumps(real_d),
            "opponent_deck": json.dumps(meme_d),
            "win": 1,
            "player_trophies": 9000,
            "opponent_trophies": 9000,
            "battle_time": "synthetic_constraint_v1"
        })

        # Pair 2: Meme Deck (P1) vs Real Deck (P2) -> Win = 0 (Anti-symmetric!)
        new_rows.append({
            "player_deck": json.dumps(meme_d),
            "opponent_deck": json.dumps(real_d),
            "win": 0,
            "player_trophies": 9000,
            "opponent_trophies": 9000,
            "battle_time": "synthetic_constraint_v1"
        })

    # -------------------------------------------------------------
    # Category 2: Real Deck vs. All-Spell / 5+ Spell Decks
    # -------------------------------------------------------------
    for _ in range(num_samples_per_category):
        real_d = random.choice(real_decks)
        
        # All spell or 6+ spells
        num_spells = random.randint(6, 8)
        spell_sample = random.sample(spells, num_spells)
        filler = random.sample(cheap_swarms, 8 - num_spells) if num_spells < 8 else []
        all_spell_d = spell_sample + filler
        random.shuffle(all_spell_d)

        # Real wins (1), Spell loses (0)
        new_rows.append({
            "player_deck": json.dumps(real_d),
            "opponent_deck": json.dumps(all_spell_d),
            "win": 1,
            "player_trophies": 9000,
            "opponent_trophies": 9000,
            "battle_time": "synthetic_constraint_v1"
        })
        new_rows.append({
            "player_deck": json.dumps(all_spell_d),
            "opponent_deck": json.dumps(real_d),
            "win": 0,
            "player_trophies": 9000,
            "opponent_trophies": 9000,
            "battle_time": "synthetic_constraint_v1"
        })

    # -------------------------------------------------------------
    # Category 3: Real Deck vs. 0-Troop (All Buildings + Spells)
    # -------------------------------------------------------------
    for _ in range(num_samples_per_category):
        real_d = random.choice(real_decks)
        
        # 4 buildings + 4 spells
        b_sample = random.sample(buildings, min(len(buildings), 4))
        s_sample = random.sample(spells, 8 - len(b_sample))
        troll_d = b_sample + s_sample
        random.shuffle(troll_d)

        new_rows.append({
            "player_deck": json.dumps(real_d),
            "opponent_deck": json.dumps(troll_d),
            "win": 1,
            "player_trophies": 9000,
            "opponent_trophies": 9000,
            "battle_time": "synthetic_constraint_v1"
        })
        new_rows.append({
            "player_deck": json.dumps(troll_d),
            "opponent_deck": json.dumps(real_d),
            "win": 0,
            "player_trophies": 9000,
            "opponent_trophies": 9000,
            "battle_time": "synthetic_constraint_v1"
        })

    # -------------------------------------------------------------
    # Category 4: Heavy Beatdown vs. Zero Tank / Zero Air Defense Swarms
    # -------------------------------------------------------------
    beatdown_tanks = [c["id"] for c in card_lib.values() if c["name"] in ["Golem", "P.E.K.K.A", "Electro Giant", "Mega Knight", "Lava Hound"]]
    for _ in range(num_samples_per_category):
        # Heavy beatdown deck with splash
        tank = random.choice(beatdown_tanks)
        heavy_d = [tank] + random.sample(win_condition_ids + spells[:4] + troops[:10], 7)

        # Low HP swarm only deck
        fragile_d = random.sample(cheap_swarms, 8)

        new_rows.append({
            "player_deck": json.dumps(heavy_d),
            "opponent_deck": json.dumps(fragile_d),
            "win": 1,
            "player_trophies": 9000,
            "opponent_trophies": 9000,
            "battle_time": "synthetic_constraint_v1"
        })
        new_rows.append({
            "player_deck": json.dumps(fragile_d),
            "opponent_deck": json.dumps(heavy_d),
            "win": 0,
            "player_trophies": 9000,
            "opponent_trophies": 9000,
            "battle_time": "synthetic_constraint_v1"
        })

    synthetic_df = pd.DataFrame(new_rows)
    print(f"Generated {len(synthetic_df)} synthetic constraint matches.")

    # 2. Merge with original matches_with_features.parquet
    original_path = PROJECT_ROOT / "matches_with_features.parquet"
    if original_path.exists():
        print(f"Loading original dataset from {original_path}...")
        orig_df = pd.read_parquet(original_path)
        print(f"Original dataset shape: {orig_df.shape}")

        # Align columns
        for col in orig_df.columns:
            if col not in synthetic_df.columns:
                synthetic_df[col] = 0

        synthetic_df = synthetic_df[orig_df.columns]
        augmented_df = pd.concat([orig_df, synthetic_df], ignore_index=True)
    else:
        augmented_df = synthetic_df

    # 3. Save augmented parquet
    out_dir = PROJECT_ROOT / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    output_path = out_dir / "augmented_training_dataset.parquet"
    augmented_df.to_parquet(output_path, index=False)

    print(f"\n[SUCCESS] Augmented training dataset saved to:")
    print(f" -> {output_path}")
    print(f"Total Rows: {len(augmented_df):,} matches ({len(orig_df):,} real + {len(synthetic_df):,} synthetic constraints)")
    print("\nYou can now retrain the model with:")
    print("  python train.py --config config/training_config.yaml")

if __name__ == "__main__":
    main()
