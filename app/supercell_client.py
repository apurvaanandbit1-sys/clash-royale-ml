"""
Supercell Clash Royale API Gateway with strict tag validation,
bounded TTL caching, proxy URL support, and sample fallback.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote, urlparse

import httpx

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_PLAYER_PATH = PROJECT_ROOT / "artifacts" / "sample_player.json"
TAG_PATTERN = re.compile(r"^[0289PYLQGRJCUV]{3,15}$")

CACHE_MAX_ENTRIES = 256
CACHE_FRESH_TTL_SECONDS = 60.0

# In-memory bounded LRU+TTL cache: key -> (fetched_at_monotonic, payload)
_cache: OrderedDict[Tuple[str, str], Tuple[float, Any]] = OrderedDict()
_last_fallback_reason: Optional[str] = None


def clear_cache() -> None:
    """Clears the in-memory Supercell API cache and fallback reason (useful for tests)."""
    global _last_fallback_reason
    _cache.clear()
    _last_fallback_reason = None


def get_last_fallback_reason() -> Optional[str]:
    """Returns the most recent non-sensitive fallback reason, if any."""
    return _last_fallback_reason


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


def _iso_from_age(age_seconds: float) -> str:
    ts = time.time() - max(0.0, age_seconds)
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _load_sample_data() -> Dict[str, Any]:
    with open(SAMPLE_PLAYER_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _get_cached(key: Tuple[str, str]) -> Tuple[Any | None, bool, float]:
    """Returns (payload, is_fresh, age_seconds) from cache, or (None, False, 0.0)."""
    if key not in _cache:
        return None, False, 0.0
    ts, payload = _cache[key]
    _cache.move_to_end(key)
    age = max(0.0, time.monotonic() - ts)
    is_fresh = age <= CACHE_FRESH_TTL_SECONDS
    return payload, is_fresh, round(age, 2)


def _set_cached(key: Tuple[str, str], payload: Any) -> None:
    _cache[key] = (time.monotonic(), payload)
    _cache.move_to_end(key)
    while len(_cache) > CACHE_MAX_ENTRIES:
        _cache.popitem(last=False)


def _sanitize_error(exc: Exception, api_key: str) -> str:
    msg = str(exc)
    if api_key:
        msg = msg.replace(api_key, "[REDACTED]")
    return f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__


def _fetch_from_supercell(
    kind: str,
    normalized_tag: str,
    endpoint_suffix: str,
) -> Tuple[Any, str, str, float]:
    """
    Fetches player profile or battlelog with TTL cache + stale-on-error + sample fallback.
    Returns (payload, source, fetched_at_iso, age_seconds).
    """
    global _last_fallback_reason
    cache_key = (kind, normalized_tag)
    cached_payload, is_fresh, age_seconds = _get_cached(cache_key)
    if cached_payload is not None and is_fresh:
        return cached_payload, "cached", _iso_from_age(age_seconds), age_seconds

    api_key = os.getenv("CR_API_KEY", "").strip()
    base_url = os.getenv("CR_API_BASE_URL", "https://api.clashroyale.com/v1").rstrip("/")
    target_host = urlparse(base_url).netloc or base_url

    if not api_key:
        _last_fallback_reason = "CR_API_KEY not configured"
        if cached_payload is not None:
            return cached_payload, "cached", _iso_from_age(age_seconds), age_seconds
        sample = _load_sample_data()
        payload = sample["profile"] if kind == "profile" else sample["battles"]
        return payload, "sample", _iso_from_age(0.0), 0.0

    encoded_tag = quote(normalized_tag, safe="")
    url = f"{base_url}/players/{encoded_tag}{endpoint_suffix}"
    headers = {"Authorization": f"Bearer {api_key}"}

    try:
        resp = httpx.get(url, headers=headers, timeout=10.0)
        if resp.status_code == 200:
            data = resp.json()
            _set_cached(cache_key, data)
            _last_fallback_reason = None
            return data, "live", _iso_from_age(0.0), 0.0
        if resp.status_code == 404:
            _last_fallback_reason = f"HTTP 404 from {target_host}"
            logger.warning("Supercell API 404 (host=%s, kind=%s)", target_host, kind)
            raise LookupError(f"Player {normalized_tag} not found on Supercell API.")

        snippet = (resp.text or "")[:160].replace(api_key, "[REDACTED]")
        _last_fallback_reason = f"HTTP {resp.status_code} from {target_host}"
        logger.warning(
            "Supercell API non-200 response: status=%s host=%s detail=%s",
            resp.status_code,
            target_host,
            snippet,
        )
        if cached_payload is not None:
            return cached_payload, "cached", _iso_from_age(age_seconds), age_seconds
        sample = _load_sample_data()
        payload = sample["profile"] if kind == "profile" else sample["battles"]
        return payload, "sample", _iso_from_age(0.0), 0.0
    except httpx.HTTPError as exc:
        sanitized = _sanitize_error(exc, api_key)
        _last_fallback_reason = f"{type(exc).__name__} from {target_host}"
        logger.warning(
            "Supercell API request failed: host=%s error=%s",
            target_host,
            sanitized,
        )
        if cached_payload is not None:
            return cached_payload, "cached", _iso_from_age(age_seconds), age_seconds
        sample = _load_sample_data()
        payload = sample["profile"] if kind == "profile" else sample["battles"]
        return payload, "sample", _iso_from_age(0.0), 0.0


def fetch_player_profile(raw_tag: str) -> Tuple[Dict[str, Any], str, str, str, float]:
    """Returns (profile_dict, normalized_tag, source, fetched_at, age_seconds)."""
    norm_tag = normalize_player_tag(raw_tag)
    data, source, fetched_at, age_seconds = _fetch_from_supercell("profile", norm_tag, "")
    return data, norm_tag, source, fetched_at, age_seconds


def fetch_player_battles(raw_tag: str) -> Tuple[List[Dict[str, Any]], str, str, str, float]:
    """Returns (battles_list, normalized_tag, source, fetched_at, age_seconds)."""
    norm_tag = normalize_player_tag(raw_tag)
    data, source, fetched_at, age_seconds = _fetch_from_supercell("battles", norm_tag, "/battlelog")
    return data, norm_tag, source, fetched_at, age_seconds
