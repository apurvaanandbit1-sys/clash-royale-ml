import sqlite3
import json
from collections import Counter

DB_PATH = "data/clashroyale_stage3_100k.db"


def analyze_dataset():
    path = DB_PATH.replace("\\", "/")

    con = sqlite3.connect(
        f"file:{path}?mode=ro",
        uri=True
    )

    cur = con.cursor()

    print("=" * 55)
    print("CLASH ROYALE DATASET ANALYSIS")
    print("=" * 55)

    # 1. Battles per day
    print("\n1. BATTLES PER DAY")

    rows = cur.execute("""
        SELECT SUBSTR(battle_time, 1, 8) AS day,
               COUNT(*) AS total
        FROM battles
        GROUP BY day
        ORDER BY day
    """).fetchall()

    for day, count in rows:
        print(day, count)

    # 2. Most frequently occurring players
    print("\n2. PLAYER FREQUENCY")

    rows = cur.execute("""
        SELECT player_tag, COUNT(*) AS total
        FROM (
            SELECT player_tag FROM battles
            UNION ALL
            SELECT opponent_tag FROM battles
        )
        GROUP BY player_tag
        ORDER BY total DESC
        LIMIT 15
    """).fetchall()

    for player, count in rows:
        print(player, count)

    # 3. Check raw game-mode distribution
    print("\n3. RAW GAME MODES")

    rows = cur.execute("""
        SELECT raw_battle_json
        FROM battles
    """).fetchall()

    modes = Counter()
    ladder_flags = Counter()
    malformed = 0

    for (raw,) in rows:
        try:
            data = json.loads(raw)

            game_mode = data.get("gameMode", {})
            if isinstance(game_mode, dict):
                mode_name = game_mode.get("name", "Unknown")
            else:
                mode_name = "Unknown"

            modes[mode_name] += 1

            ladder = data.get("isLadderTournament")
            ladder_flags[str(ladder)] += 1

        except (json.JSONDecodeError, TypeError):
            malformed += 1

    for mode, count in modes.most_common():
        print(f"{mode}: {count}")

    print("\nLadder flags:", dict(ladder_flags))
    print("Malformed JSON:", malformed)

    # 4. Deck diversity
    print("\n4. DECK DIVERSITY")

    player_decks = set()
    opponent_decks = set()

    rows = cur.execute("""
        SELECT player_deck, opponent_deck
        FROM battles
    """)

    for player_deck, opponent_deck in rows:
        try:
            p = tuple(sorted(json.loads(player_deck)))
            o = tuple(sorted(json.loads(opponent_deck)))

            player_decks.add(p)
            opponent_decks.add(o)

        except (json.JSONDecodeError, TypeError):
            continue

    print("Unique player-side decks:", len(player_decks))
    print("Unique opponent-side decks:", len(opponent_decks))

    con.close()

    print("\nANALYSIS COMPLETE")


if __name__ == "__main__":
    analyze_dataset()