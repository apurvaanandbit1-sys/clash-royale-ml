import sqlite3
import json
import os

DB_PATH = "data/clashroyale_stage3_100k.db"


def verify_database():
    if not os.path.exists(DB_PATH):
        print("Database file not found:", DB_PATH)
        return

    print("=" * 60)
    print("CLASH ROYALE DATABASE VERIFICATION")
    print("=" * 60)

    print(f"File size: {os.path.getsize(DB_PATH) / (1024 * 1024):.2f} MB")

    # Open database in read-only mode
    db_uri = "file:" + os.path.abspath(DB_PATH).replace("\\", "/") + "?mode=ro"
    con = sqlite3.connect(db_uri, uri=True)
    cur = con.cursor()

    # 1. Check database integrity
    print("\n1. DATABASE INTEGRITY")

    result = cur.execute("PRAGMA integrity_check").fetchone()
    print("Integrity:", result[0])

    # 2. Find all tables
    print("\n2. TABLES AND ROW COUNTS")

    tables = cur.execute("""
        SELECT name
        FROM sqlite_master
        WHERE type = 'table'
        AND name NOT LIKE 'sqlite_%'
        ORDER BY name
    """).fetchall()

    if not tables:
        print("No tables found!")
        con.close()
        return

    for (table,) in tables:
        count = cur.execute(
            f'SELECT COUNT(*) FROM "{table}"'
        ).fetchone()[0]

        print(f"{table}: {count:,} rows")

    # 3. Inspect every table's columns
    print("\n3. TABLE SCHEMAS")

    for (table,) in tables:
        print(f"\nTable: {table}")

        columns = cur.execute(
            f'PRAGMA table_info("{table}")'
        ).fetchall()

        for column in columns:
            print(f"  {column[1]} ({column[2]})")

    # 4. Inspect sample records from the battles table
    print("\n4. SAMPLE BATTLE RECORDS")

    battle_table = next(
        (t for (t,) in tables if t.lower() == "battles"),
        None
    )

    if battle_table:
        columns = cur.execute(
            f'PRAGMA table_info("{battle_table}")'
        ).fetchall()

        column_names = [column[1] for column in columns]

        print("Available columns:", column_names)

        rows = cur.execute(
            f'SELECT * FROM "{battle_table}" LIMIT 3'
        ).fetchall()

        for index, row in enumerate(rows, 1):
            print(f"\nBattle {index}:")

            for name, value in zip(column_names, row):
                text = str(value)

                if len(text) > 200:
                    text = text[:200] + "..."

                print(f"  {name}: {text}")

        # 5. Check duplicate identifiers
        print("\n5. DUPLICATE CHECK")

        id_column = next(
            (
                name for name in column_names
                if name.lower() in ("battle_id", "battle_key")
            ),
            None
        )

        if id_column:
            total, unique = cur.execute(
                f'''
                SELECT COUNT(*), COUNT(DISTINCT "{id_column}")
                FROM "{battle_table}"
                '''
            ).fetchone()

            print("Total records:", total)
            print("Unique identifiers:", unique)
            print("Duplicate identifiers:", total - unique)
        else:
            print("No battle_id/battle_key column found.")
            print("We need to inspect the schema to choose a suitable key.")

        # 6. Check raw JSON if it exists
        json_column = next(
            (
                name for name in column_names
                if name.lower() in ("raw_battle_json", "battle_json")
            ),
            None
        )

        if json_column:
            print("\n6. RAW JSON VALIDATION")

            total = cur.execute(
                f'''
                SELECT COUNT(*)
                FROM "{battle_table}"
                WHERE "{json_column}" IS NOT NULL
                '''
            ).fetchone()[0]

            valid = 0
            invalid = 0

            rows = cur.execute(
                f'''
                SELECT "{json_column}"
                FROM "{battle_table}"
                WHERE "{json_column}" IS NOT NULL
                '''
            )

            for (raw_json,) in rows:
                try:
                    json.loads(raw_json)
                    valid += 1
                except (json.JSONDecodeError, TypeError):
                    invalid += 1

            print("Non-null JSON records:", total)
            print("Valid JSON:", valid)
            print("Invalid JSON:", invalid)

        else:
            print("\nNo raw JSON column found.")

    else:
        print("No table named 'battles' found.")

    con.close()

    print("\n" + "=" * 60)
    print("VERIFICATION FINISHED")
    print("=" * 60)


if __name__ == "__main__":
    verify_database()