import json
import os
import sqlite3
import time
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

import requests
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = Path(os.getenv("CLASH_ROYALE_DB_PATH", PROJECT_ROOT / "data" / "clashroyale.db"))

BASE_URL = "https://api.clashroyale.com/v1"
SEED_PLAYERS = ["#CG0V8QC9J"]
REQUEST_DELAY = 0.15
MAX_RETRIES = 5
RETRY_DELAY = 3
MAX_PLAYERS = 1_000_000
MAX_DEPTH = 100
MIN_TROPHIES = 8500
COMMIT_INTERVAL = 1
PRINT_EVERY = 10


class ClashRoyaleAPI:
    """Thin Supercell Clash Royale REST API client with exponential backoff."""

    def __init__(self, api_key: str | None = None, delay: float = 0.25):
        load_dotenv()
        self.api_key = api_key or os.getenv("CR_API_KEY")
        if not self.api_key:
            raise RuntimeError("CR_API_KEY not found in environment or .env")
        self.delay = delay
        self.headers = {"Authorization": f"Bearer {self.api_key}"}

    def _request(self, endpoint: str):
        url = BASE_URL + endpoint
        retries = 0
        current_delay = RETRY_DELAY
        while retries < MAX_RETRIES:
            try:
                response = requests.get(url, headers=self.headers, timeout=15)
                if response.status_code == 200:
                    time.sleep(self.delay)
                    return response.json()
                if response.status_code in (429,) or response.status_code >= 500:
                    time.sleep(current_delay)
                    retries += 1
                    current_delay *= 2
                else:
                    print(f"Request Failed [{response.status_code}]: {endpoint}")
                    return None
            except requests.exceptions.RequestException as exc:
                print(f"Network Error: {exc}. Retrying in {current_delay}s...")
                time.sleep(current_delay)
                retries += 1
                current_delay *= 2
        raise RuntimeError(f"API request failed after {MAX_RETRIES} retries: {endpoint}")

    def get_player(self, player_tag: str):
        return self._request(f"/players/{player_tag.replace('#', '%23')}")

    def get_battle_log(self, player_tag: str):
        return self._request(f"/players/{player_tag.replace('#', '%23')}/battlelog")

    def get_cards(self) -> list:
        data = self._request("/cards")
        return data.get("items", []) if data else []


class BattleParser:
    """Normalizes raw Supercell battle JSON into deduplicated 8-card match records."""

    @staticmethod
    def _extract_deck(cards: list) -> str:
        return json.dumps(sorted(card["id"] for card in cards))

    @staticmethod
    def _extract_card_levels(cards: list) -> str:
        return json.dumps({str(card["id"]): card["level"] for card in cards})

    @staticmethod
    def _generate_battle_id(player_tag: str, opponent_tag: str, battle_time: str) -> str:
        players = sorted([player_tag, opponent_tag])
        return sha256(f"{players[0]}_{players[1]}_{battle_time}".encode()).hexdigest()

    @staticmethod
    def parse(battle: dict) -> dict | None:
        team = battle["team"][0]
        opponent = battle["opponent"][0]
        if len(team.get("cards", [])) != 8 or len(opponent.get("cards", [])) != 8:
            return None

        battle_time = battle["battleTime"]
        player_crowns = team.get("crowns", 0)
        opponent_crowns = opponent.get("crowns", 0)

        return {
            "battle_id": BattleParser._generate_battle_id(team["tag"], opponent["tag"], battle_time),
            "battle_time": battle_time,
            "battle_mode": battle.get("type", "unknown"),
            "player_tag": team["tag"],
            "player_name": team["name"],
            "player_trophies": team.get("startingTrophies", 0),
            "player_crowns": player_crowns,
            "opponent_tag": opponent["tag"],
            "opponent_name": opponent["name"],
            "opponent_trophies": opponent.get("startingTrophies", 0),
            "opponent_crowns": opponent_crowns,
            "player_deck": BattleParser._extract_deck(team["cards"]),
            "opponent_deck": BattleParser._extract_deck(opponent["cards"]),
            "winner": "player" if player_crowns > opponent_crowns else "opponent",
            "win": int(player_crowns > opponent_crowns),
            "raw_battle_json": json.dumps(battle),
            "player_card_levels": BattleParser._extract_card_levels(team["cards"]),
            "opponent_card_levels": BattleParser._extract_card_levels(opponent["cards"]),
            "player_king_level": None,
            "opponent_king_level": None,
            "arena_name": battle.get("arena", {}).get("name", "unknown"),
            "collector_version": 2,
            "api_fetch_time": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }


class Database:
    """SQLite storage and BFS crawl queue for Clash Royale matches."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self.cursor = self.conn.cursor()
        self._init_schema()

    def _init_schema(self):
        self.cursor.executescript(
            """
            CREATE TABLE IF NOT EXISTS battles (
                battle_id TEXT PRIMARY KEY,
                battle_time TEXT,
                battle_mode TEXT,
                player_tag TEXT,
                player_name TEXT,
                player_trophies INTEGER,
                player_crowns INTEGER,
                opponent_tag TEXT,
                opponent_name TEXT,
                opponent_trophies INTEGER,
                opponent_crowns INTEGER,
                player_deck TEXT,
                opponent_deck TEXT,
                winner TEXT,
                win INTEGER,
                raw_battle_json TEXT,
                player_card_levels TEXT,
                opponent_card_levels TEXT,
                player_king_level INTEGER,
                opponent_king_level INTEGER,
                arena_name TEXT,
                collector_version INTEGER,
                api_fetch_time TEXT
            );
            CREATE TABLE IF NOT EXISTS players (
                player_tag TEXT PRIMARY KEY,
                player_name TEXT,
                trophies INTEGER,
                processed INTEGER DEFAULT 0,
                last_crawled TEXT
            );
            CREATE TABLE IF NOT EXISTS crawl_queue (
                player_tag TEXT PRIMARY KEY,
                depth INTEGER DEFAULT 0,
                status TEXT DEFAULT 'pending'
            );
            """
        )

    def commit(self):
        self.conn.commit()

    def close(self):
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, _exc_value, _traceback):
        if exc_type is None:
            self.commit()
        else:
            self.conn.rollback()
        self.close()

    def add_player(self, tag: str, name: str = "", trophies: int = 0):
        self.cursor.execute(
            "INSERT OR IGNORE INTO players (player_tag, player_name, trophies) VALUES (?, ?, ?)",
            (tag, name, trophies),
        )

    def mark_processed(self, tag: str):
        self.cursor.execute(
            "UPDATE players SET processed=1, last_crawled=datetime('now') WHERE player_tag=?",
            (tag,),
        )

    def queue_empty(self) -> bool:
        return self.cursor.execute("SELECT 1 FROM crawl_queue LIMIT 1").fetchone() is None

    def enqueue_player(self, tag: str, depth: int = 0):
        self.cursor.execute(
            "INSERT OR IGNORE INTO crawl_queue (player_tag, depth, status) VALUES (?, ?, 'pending')",
            (tag, depth),
        )

    def recover_queue(self):
        self.cursor.execute("UPDATE crawl_queue SET status='pending' WHERE status='processing'")

    def pop_next_player(self):
        row = self.cursor.execute(
            "SELECT player_tag, depth FROM crawl_queue WHERE status='pending' ORDER BY depth ASC LIMIT 1"
        ).fetchone()
        if not row:
            return None
        self.cursor.execute("UPDATE crawl_queue SET status='processing' WHERE player_tag=?", (row["player_tag"],))
        return row["player_tag"], row["depth"]

    def mark_queue_done(self, tag: str):
        self.cursor.execute("UPDATE crawl_queue SET status='done' WHERE player_tag=?", (tag,))

    def insert_battle(self, record: dict):
        cols = ", ".join(record.keys())
        placeholders = ", ".join(["?"] * len(record))
        self.cursor.execute(
            f"INSERT OR IGNORE INTO battles ({cols}) VALUES ({placeholders})",
            tuple(record.values()),
        )

    def count_battles(self) -> int:
        return self.cursor.execute("SELECT COUNT(*) FROM battles").fetchone()[0]


def fetch_card_library(output_path: Path | None = None):
    """Fetches card metadata from the Supercell API and writes artifacts/card_library.json."""
    api = ClashRoyaleAPI()
    cards = api.get_cards()
    library = {
        str(c["id"]): {
            "id": c["id"],
            "name": c["name"],
            "elixir": c.get("elixirCost"),
            "rarity": c.get("rarity"),
            "maxLevel": c.get("maxLevel"),
            "icon": c.get("iconUrls", {}).get("medium"),
        }
        for c in cards
    }
    target = output_path or (PROJECT_ROOT / "artifacts" / "card_library.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8") as f:
        json.dump(library, f, indent=2)
    print(f"Saved {len(library)} cards to {target}")


def run_crawler(max_players: int = MAX_PLAYERS):
    """Crawls ladder battles starting from SEED_PLAYERS into SQLite."""
    api = ClashRoyaleAPI(delay=REQUEST_DELAY)
    with Database() as db:
        if db.queue_empty():
            for tag in SEED_PLAYERS:
                db.enqueue_player(tag)
            db.commit()
        db.recover_queue()
        db.commit()

        crawled = 0
        while crawled < max_players:
            item = db.pop_next_player()
            if not item:
                break
            tag, depth = item
            battles = api.get_battle_log(tag) or []
            for raw in battles:
                parsed = BattleParser.parse(raw)
                if parsed and parsed["player_trophies"] >= MIN_TROPHIES:
                    db.insert_battle(parsed)
                    if depth + 1 <= MAX_DEPTH:
                        db.enqueue_player(parsed["opponent_tag"], depth + 1)
            db.mark_processed(tag)
            db.mark_queue_done(tag)
            crawled += 1
            if crawled % COMMIT_INTERVAL == 0:
                db.commit()
            if crawled % PRINT_EVERY == 0:
                print(f"Crawled {crawled} players | Total battles: {db.count_battles()}")


if __name__ == "__main__":
    run_crawler()
