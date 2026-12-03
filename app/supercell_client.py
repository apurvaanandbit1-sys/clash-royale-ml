"""
Supercell Clash Royale API Gateway with strict tag validation,
bounded TTL caching, proxy URL support, and sample fallback.
"""

from __future__ import annotations

import json
import os
import re
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Tuple
from urllib.parse import quote

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_PLAYER_PATH = PROJECT_ROOT / "artifacts" / "sample_player.json"
TAG_PATTERN = re.compile(r"^[0289PYLQGRJCUV]{3,15}$")

CACHE_MAX_ENTRIES = 256
CACHE_FRESH_TTL_SECONDS = 60.0

# In-memory bounded LRU+TTL cache: key -> (fetched_at_monotonic, payload)
_cache: OrderedDict[Tuple[str, str], Tuple[float, Any]] = OrderedDict()


def clear_cache() -> None:
    """Clears the in-memory Supercell API cache (useful for tests)."""
    _cache.clear()


def normalize_player_tag(raw_tag: str) -> str:
    """
    Validates and normalizes a Clash Royale player tag.
    Strips whitespace and leading '#', uppercases, and validates against
    Supercell's allowed character set ^[0289PYLQGRJCUV]{3,15}$.
    Returns '#TAG' on success or raises ValueError on invalid input.
    """
    cleaned = raw_tag.strip().upper().lstrip("#")
    if not TAG_PATTERN.match(cleaned):
        raise ValueError(
            "Invalid Clash Royale player tag. Must be 3-15 characters from [0289PYLQGRJCUV]."
        )
    return f"#{cleaned}"


def _load_sample_data() -> Dict[str, Any]:
    with open(SAMPLE_PLAYER_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _get_cached(key: Tuple[str, str]) -> Tuple[Any | None, bool]:
    """Returns (payload, is_fresh) from cache, or (None, False) if absent."""
    if key not in _cache:
        return None, False
    ts, payload = _cache[key]
    _cache.move_to_end(key)
    is_fresh = (time.monotonic() - ts) <= CACHE_FRESH_TTL_SECONDS
    return payload, is_fresh


def _set_cached(key: Tuple[str, str], payload: Any) -> None:
    _cache[key] = (time.monotonic(), payload)
    _cache.move_to_end(key)
    while len(_cache) > CACHE_MAX_ENTRIES:
        _cache.popitem(last=False)


def _fetch_from_supercell(
    kind: str,
    normalized_tag: str,
    endpoint_suffix: str,
) -> Tuple[Any, str]:
    """
    Fetches player profile or battlelog with TTL cache + stale-on-error + sample fallback.
    Returns (payload, source) where source is 'live' | 'cached' | 'sample'.
    """
    cache_key = (kind, normalized_tag)
    cached_payload, is_fresh = _get_cached(cache_key)
    if cached_payload is not None and is_fresh:
        return cached_payload, "cached"

    api_key = os.getenv("CR_API_KEY", "").strip()
    base_url = os.getenv("CR_API_BASE_URL", "https://api.clashroyale.com/v1").rstrip("/")

    if not api_key:
        if cached_payload is not None:
            return cached_payload, "cached"
        sample = _load_sample_data()
        return (sample["profile"] if kind == "profile" else sample["battles"]), "sample"

    encoded_tag = quote(normalized_tag, safe="")
    url = f"{base_url}/players/{encoded_tag}{endpoint_suffix}"
    headers = {"Authorization": f"Bearer {api_key}"}

    try:
        resp = httpx.get(url, headers=headers, timeout=10.0)
        if resp.status_code == 200:
            data = resp.json()
            _set_cached(cache_key, data)
            return data, "live"
        if resp.status_code == 404:
            raise LookupError(f"Player {normalized_tag} not found on Supercell API.")
        # 403 / 429 / 5xx -> fall back to stale cache if available, else sample
        if cached_payload is not None:
            return cached_payload, "cached"
        sample = _load_sample_data()
        return (sample["profile"] if kind == "profile" else sample["battles"]), "sample"
    except httpx.HTTPError:
        if cached_payload is not None:
            return cached_payload, "cached"
        sample = _load_sample_data()
        return (sample["profile"] if kind == "profile" else sample["battles"]), "sample"


def fetch_player_profile(raw_tag: str) -> Tuple[Dict[str, Any], str, str]:
    """Returns (profile_dict, normalized_tag, source)."""
    norm_tag = normalize_player_tag(raw_tag)
    data, source = _fetch_from_supercell("profile", norm_tag, "")
    return data, norm_tag, source


def fetch_player_battles(raw_tag: str) -> Tuple[List[Dict[str, Any]], str, str]:
    """Returns (battles_list, normalized_tag, source)."""
    norm_tag = normalize_player_tag(raw_tag)
    data, source = _fetch_from_supercell("battles", norm_tag, "/battlelog")
    return data, norm_tag, source
