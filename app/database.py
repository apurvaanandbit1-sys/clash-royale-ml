"""
SQLite Operational Database for users, saved_decks, and battle_audits.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def get_db_path() -> Path:
    env_path = os.getenv("APP_DB_PATH")
    if env_path:
        return Path(env_path)
    return PROJECT_ROOT / "data" / "app.db"


def get_db() -> sqlite3.Connection:
    """Opens a fresh per-request SQLite connection with WAL, FK, and busy_timeout pragmas."""
    db_path = get_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA busy_timeout = 5000;")
    return conn


def init_db() -> None:
    """Initializes operational tables if they do not already exist."""
    conn = get_db()
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                cr_player_tag TEXT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS saved_decks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                name TEXT NOT NULL,
                cards_json TEXT NOT NULL,
                evo_ids_json TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS battle_audits (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                player_tag TEXT NOT NULL,
                battle_time TEXT NOT NULL,
                game_mode TEXT NOT NULL,
                result TEXT NOT NULL,
                player_deck_json TEXT NOT NULL,
                opponent_deck_json TEXT NOT NULL,
                predicted_win_prob REAL NOT NULL,
                level_gap REAL NULL,
                model_version TEXT NOT NULL DEFAULT 'v1.1-dl3-hybrid',
                created_at TEXT NOT NULL,
                UNIQUE(player_tag, battle_time)
            );
            """
        )
        # Safe migration for existing databases created before level_gap was added
        cols = {row["name"] for row in conn.execute("PRAGMA table_info(battle_audits)").fetchall()}
        if "level_gap" not in cols:
            conn.execute("ALTER TABLE battle_audits ADD COLUMN level_gap REAL NULL")
        conn.commit()
    finally:
        conn.close()
