"""
JWT Authentication & Saved Decks API Router.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import bcrypt
import jwt
from dotenv import load_dotenv
from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field
from slowapi import Limiter
from slowapi.util import get_remote_address

from app.database import get_db, init_db
from app.supercell_client import normalize_player_tag

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CARD_LIBRARY_PATH = PROJECT_ROOT / "artifacts" / "card_library.json"

JWT_ALGORITHM = "HS256"
JWT_EXP_DAYS = 7
MAX_SAVED_DECKS_PER_USER = 20
EMAIL_REGEX = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def get_jwt_secret() -> str:
    secret = os.getenv("JWT_SECRET", "").strip()
    if not secret:
        raise RuntimeError(
            "JWT_SECRET is missing or empty. Set JWT_SECRET in .env or environment variables."
        )
    return secret


# Fail fast at startup if JWT_SECRET is missing/empty
_STARTUP_JWT_SECRET = get_jwt_secret()

# Pre-computed dummy hash to keep login timing uniform when email is not found
_DUMMY_BCRYPT_HASH: bytes = bcrypt.hashpw(b"dummy-timing-guard", bcrypt.gensalt())

limiter = Limiter(key_func=get_remote_address)
bearer_scheme = HTTPBearer(auto_error=False)
router = APIRouter(prefix="/api/auth", tags=["auth"])


def _load_valid_card_ids() -> set[int]:
    if not CARD_LIBRARY_PATH.exists():
        return set()
    with open(CARD_LIBRARY_PATH, "r", encoding="utf-8") as f:
        return {int(k) for k in json.load(f).keys()}


_VALID_CARD_IDS = _load_valid_card_ids()


class RegisterRequest(BaseModel):
    email: str
    password: str = Field(..., min_length=6, max_length=64)
    cr_player_tag: Optional[str] = None


class LoginRequest(BaseModel):
    email: str
    password: str = Field(..., min_length=6, max_length=64)


class UpdateTagRequest(BaseModel):
    cr_player_tag: str


class SaveDeckRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=60)
    card_ids: List[int]
    evo_ids: List[int] = Field(default_factory=list)


def _normalize_email(raw_email: str) -> str:
    email = raw_email.strip().lower()
    if not EMAIL_REGEX.match(email):
        raise HTTPException(status_code=400, detail="Invalid email address format.")
    return email


def _create_access_token(user_id: int) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": str(user_id),
        "iat": now,
        "exp": now + timedelta(days=JWT_EXP_DAYS),
    }
    return jwt.encode(payload, get_jwt_secret(), algorithm=JWT_ALGORITHM)


def _serialize_user(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "id": row["id"],
        "email": row["email"],
        "cr_player_tag": row["cr_player_tag"],
        "created_at": row["created_at"],
    }


def _serialize_deck(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "id": row["id"],
        "name": row["name"],
        "card_ids": json.loads(row["cards_json"]),
        "evo_ids": json.loads(row["evo_ids_json"]),
        "created_at": row["created_at"],
    }


def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
) -> Dict[str, Any]:
    unauth = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired authentication token.",
        headers={"WWW-Authenticate": "Bearer"},
    )
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise unauth

    try:
        payload = jwt.decode(
            credentials.credentials,
            get_jwt_secret(),
            algorithms=[JWT_ALGORITHM],
            options={"require": ["exp", "sub"]},
        )
        user_id = int(payload["sub"])
    except (jwt.PyJWTError, ValueError, KeyError):
        raise unauth

    init_db()
    conn = get_db()
    try:
        row = conn.execute(
            "SELECT id, email, cr_player_tag, created_at FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
    finally:
        conn.close()

    if row is None:
        raise unauth
    return _serialize_user(row)


@router.post("/register", status_code=status.HTTP_201_CREATED)
@limiter.limit("10/minute")
def register(request: Request, req: RegisterRequest):
    email = _normalize_email(req.email)
    norm_tag: Optional[str] = None
    if req.cr_player_tag is not None and req.cr_player_tag.strip():
        try:
            norm_tag = normalize_player_tag(req.cr_player_tag)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    pw_hash = bcrypt.hashpw(req.password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    init_db()
    conn = get_db()
    try:
        try:
            cur = conn.execute(
                "INSERT INTO users (email, password_hash, cr_player_tag, created_at) VALUES (?, ?, ?, ?)",
                (email, pw_hash, norm_tag, now_iso),
            )
            conn.commit()
        except sqlite3.IntegrityError:
            raise HTTPException(status_code=409, detail="An account with this email already exists.")

        user_row = conn.execute(
            "SELECT id, email, cr_player_tag, created_at FROM users WHERE id = ?",
            (cur.lastrowid,),
        ).fetchone()
    finally:
        conn.close()

    user = _serialize_user(user_row)
    return {
        "access_token": _create_access_token(user["id"]),
        "token_type": "bearer",
        "user": user,
    }


@router.post("/login")
@limiter.limit("10/minute")
def login(request: Request, req: LoginRequest):
    email = req.email.strip().lower()
    init_db()
    conn = get_db()
    try:
        row = conn.execute(
            "SELECT id, email, password_hash, cr_player_tag, created_at FROM users WHERE email = ?",
            (email,),
        ).fetchone()
    finally:
        conn.close()

    pw_bytes = req.password.encode("utf-8")
    if row is None:
        bcrypt.checkpw(pw_bytes, _DUMMY_BCRYPT_HASH)
        raise HTTPException(status_code=401, detail="Invalid email or password.")

    if not bcrypt.checkpw(pw_bytes, row["password_hash"].encode("utf-8")):
        raise HTTPException(status_code=401, detail="Invalid email or password.")

    user = _serialize_user(row)
    return {
        "access_token": _create_access_token(user["id"]),
        "token_type": "bearer",
        "user": user,
    }


@router.get("/me")
def get_me(current_user: Dict[str, Any] = Depends(get_current_user)):
    init_db()
    conn = get_db()
    try:
        rows = conn.execute(
            "SELECT id, name, cards_json, evo_ids_json, created_at FROM saved_decks WHERE user_id = ? ORDER BY id DESC",
            (current_user["id"],),
        ).fetchall()
    finally:
        conn.close()

    return {
        "user": current_user,
        "saved_decks": [_serialize_deck(r) for r in rows],
    }


@router.patch("/tag")
def update_tag(req: UpdateTagRequest, current_user: Dict[str, Any] = Depends(get_current_user)):
    try:
        norm_tag = normalize_player_tag(req.cr_player_tag)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    init_db()
    conn = get_db()
    try:
        conn.execute(
            "UPDATE users SET cr_player_tag = ? WHERE id = ?",
            (norm_tag, current_user["id"]),
        )
        conn.commit()
        row = conn.execute(
            "SELECT id, email, cr_player_tag, created_at FROM users WHERE id = ?",
            (current_user["id"],),
        ).fetchone()
    finally:
        conn.close()

    return _serialize_user(row)


@router.post("/decks", status_code=status.HTTP_201_CREATED)
def save_deck(req: SaveDeckRequest, current_user: Dict[str, Any] = Depends(get_current_user)):
    name = req.name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="Deck name must not be empty.")
    if len(req.card_ids) != 8 or len(set(req.card_ids)) != 8:
        raise HTTPException(status_code=400, detail="Deck must contain exactly 8 unique card IDs.")
    if _VALID_CARD_IDS and not all(cid in _VALID_CARD_IDS for cid in req.card_ids):
        raise HTTPException(status_code=400, detail="Deck contains unknown card IDs.")
    if len(req.evo_ids) > 2:
        raise HTTPException(status_code=400, detail="At most 2 Evolution slots are allowed.")
    if not set(req.evo_ids).issubset(set(req.card_ids)):
        raise HTTPException(status_code=400, detail="evo_ids must be a subset of card_ids.")

    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    init_db()
    conn = get_db()
    try:
        count = conn.execute(
            "SELECT COUNT(*) FROM saved_decks WHERE user_id = ?",
            (current_user["id"],),
        ).fetchone()[0]
        if count >= MAX_SAVED_DECKS_PER_USER:
            raise HTTPException(
                status_code=400,
                detail=f"Maximum of {MAX_SAVED_DECKS_PER_USER} saved decks reached.",
            )

        cur = conn.execute(
            "INSERT INTO saved_decks (user_id, name, cards_json, evo_ids_json, created_at) VALUES (?, ?, ?, ?, ?)",
            (current_user["id"], name, json.dumps(req.card_ids), json.dumps(req.evo_ids), now_iso),
        )
        conn.commit()
        row = conn.execute(
            "SELECT id, name, cards_json, evo_ids_json, created_at FROM saved_decks WHERE id = ?",
            (cur.lastrowid,),
        ).fetchone()
    finally:
        conn.close()

    return _serialize_deck(row)


@router.delete("/decks/{deck_id}")
def delete_deck(deck_id: int, current_user: Dict[str, Any] = Depends(get_current_user)):
    init_db()
    conn = get_db()
    try:
        cur = conn.execute(
            "DELETE FROM saved_decks WHERE id = ? AND user_id = ?",
            (deck_id, current_user["id"]),
        )
        conn.commit()
        deleted = cur.rowcount
    finally:
        conn.close()

    if deleted == 0:
        raise HTTPException(status_code=404, detail="Saved deck not found.")
    return {"deleted": True, "id": deck_id}
