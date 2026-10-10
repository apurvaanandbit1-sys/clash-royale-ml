import sqlite3
import json
import os
from collections import Counter

DB_PATH = "data/clashroyale_stage3_100k.db"


def audit_battles():
    if not os.path.exists(DB_PATH):
        print("Database not found:", DB_PATH)
        return

    path = os.path.abspath(DB_PATH).replace("\\", "/")
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    cur = con.cursor()

    total = cur.execute(
        "SELECT COUNT(*) FROM battles"
    ).fetchone()[0]

    print("=" * 55)
    print("CLASH ROYALE BATTLE DATA AUDIT")
    print("=" * 55)

    print(f"\nTotal battles: {total:,}")

    # 1. Missing values
    print("\n1. MISSING VALUES")

    columns = [
        "battle_id",
        "battle_time",
        "player_tag",
        "opponent_tag",
        "player_deck",
        "opponent_deck",
        "winner",
        "win",
        "raw_battle_json"
    ]

    for col in columns:
        count = cur.execute(
            f"""
            SELECT COUNT(*)
            FROM battles
            WHERE "{col}" IS NULL OR TRIM("{col}") = ''
            """
        ).fetchone()[0]

        print(f"{col}: {count:,} missing")

    # 2. Unique identifiers
    print("\n2. BATTLE IDENTIFIERS")

    unique_ids = cur.execute(
        """
        SELECT COUNT(DISTINCT battle_id)
        FROM battles
        WHERE battle_id IS NOT NULL
        """
    ).fetchone()[0]

    print(f"Unique battle IDs: {unique_ids:,}")
    print(f"Duplicate ID rows: {total - unique_ids:,}")

    # 3. Deck validation
    print("\n3. DECK VALIDATION")

    bad_player_decks = 0
    bad_opponent_decks = 0
    invalid_player_decks = 0
    invalid_opponent_decks = 0

    rows = cur.execute(
        "SELECT player_deck, opponent_deck FROM battles"
    )

    for row in rows:
        for deck, side in [
            (row["player_deck"], "player"),
            (row["opponent_deck"], "opponent")
        ]:
            try:
                cards = json.loads(deck)

                if not isinstance(cards, list) or len(cards) != 8:
                    if side == "player":
                        bad_player_decks += 1
                    else:
                        bad_opponent_decks += 1

                elif len(set(cards)) != 8:
                    if side == "player":
                        invalid_player_decks += 1
                    else:
                        invalid_opponent_decks += 1

            except (json.JSONDecodeError, TypeError):
                if side == "player":
                    bad_player_decks += 1
                else:
                    bad_opponent_decks += 1

    print(f"Player decks not containing 8 cards: {bad_player_decks:,}")
    print(f"Opponent decks not containing 8 cards: {bad_opponent_decks:,}")
    print(f"Player decks with repeated cards: {invalid_player_decks:,}")
    print(f"Opponent decks with repeated cards: {invalid_opponent_decks:,}")

    # 4. Winner and win-label consistency
    print("\n4. WINNER LABELS")

    winner_counts = Counter()
    label_mismatches = 0
    invalid_labels = 0

    rows = cur.execute(
        "SELECT winner, win FROM battles"
    )

    for row in rows:
        winner = row["winner"]
        win = row["win"]

        winner_counts[str(winner)] += 1

        if winner not in ("player", "opponent"):
            invalid_labels += 1
            continue

        if win not in (0, 1):
            invalid_labels += 1
            continue

        expected_win = 1 if winner == "player" else 0

        if win != expected_win:
            label_mismatches += 1

    print("Winner distribution:", dict(winner_counts))
    print(f"Invalid winner/win labels: {invalid_labels:,}")
    print(f"Winner-win mismatches: {label_mismatches:,}")

    # 5. Crown consistency
    print("\n5. CROWN CHECKS")

    bad_crowns = cur.execute(
        """
        SELECT COUNT(*)
        FROM battles
        WHERE player_crowns IS NULL
           OR opponent_crowns IS NULL
           OR player_crowns < 0
           OR opponent_crowns < 0
        """
    ).fetchone()[0]

    print(f"Missing or negative crown values: {bad_crowns:,}")

    # 6. Raw JSON validity
    print("\n6. RAW JSON VALIDATION")

    valid_json = 0
    invalid_json = 0
    missing_json = 0

    rows = cur.execute(
        "SELECT raw_battle_json FROM battles"
    )

    for row in rows:
        raw = row["raw_battle_json"]

        if not raw:
            missing_json += 1
            continue

        try:
            json.loads(raw)
            valid_json += 1
        except (json.JSONDecodeError, TypeError):
            invalid_json += 1

    print(f"Valid JSON records: {valid_json:,}")
    print(f"Invalid JSON records: {invalid_json:,}")
    print(f"Missing JSON records: {missing_json:,}")

    # 7. Battle modes
    print("\n7. BATTLE MODES")

    modes = cur.execute(
        """
        SELECT battle_mode, COUNT(*) AS cnt
        FROM battles
        GROUP BY battle_mode
        ORDER BY cnt DESC
        """
    ).fetchall()

    for row in modes:
        print(f"{row['battle_mode']}: {row['cnt']:,}")

    # 8. Timestamp range
    print("\n8. BATTLE TIMESTAMPS")

    times = cur.execute(
        """
        SELECT MIN(battle_time), MAX(battle_time)
        FROM battles
        """
    ).fetchone()

    print("Earliest:", times[0])
    print("Latest:", times[1])

    con.close()

    print("\n" + "=" * 55)
    print("AUDIT COMPLETE")
    print("=" * 55)


if __name__ == "__main__":
    audit_battles()