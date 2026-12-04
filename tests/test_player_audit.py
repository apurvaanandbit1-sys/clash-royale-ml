import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from app.database import get_db, init_db
from app.main import app
from app.supercell_client import (
    CACHE_FRESH_TTL_SECONDS,
    _cache,
    clear_cache,
    normalize_player_tag,
)


class TestPlayerAuditAndCalibration(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "test_app.db"
        self.prev_db_env = os.environ.get("APP_DB_PATH")
        self.prev_key_env = os.environ.get("CR_API_KEY")
        os.environ["APP_DB_PATH"] = str(self.db_path)
        os.environ.pop("CR_API_KEY", None)
        clear_cache()
        self.client = TestClient(app)

    def tearDown(self):
        clear_cache()
        if self.prev_db_env is not None:
            os.environ["APP_DB_PATH"] = self.prev_db_env
        else:
            os.environ.pop("APP_DB_PATH", None)
        if self.prev_key_env is not None:
            os.environ["CR_API_KEY"] = self.prev_key_env
        else:
            os.environ.pop("CR_API_KEY", None)
        self.tmpdir.cleanup()

    def test_tag_validation_and_normalization(self):
        self.assertEqual(normalize_player_tag(" #2pp0u89 "), "#2PP0U89")
        self.assertEqual(normalize_player_tag("pylq028"), "#PYLQ028")

        for bad_tag in ("abc123", "2P", "../etc", "2PP0U89?x=1", "INVALID_TAG_123456"):
            with self.assertRaises(ValueError):
                normalize_player_tag(bad_tag)

        resp = self.client.get("/api/player/bad..tag")
        self.assertEqual(resp.status_code, 400)

    def test_battle_filtering_and_idempotent_storage(self):
        sample = json.loads((PROJECT_ROOT / "artifacts" / "sample_player.json").read_text(encoding="utf-8"))
        pvp_battle = dict(sample["battles"][0])
        party_2v2 = {
            "type": "clanMate2v2",
            "battleTime": "20261203T210000.000Z",
            "team": [pvp_battle["team"][0], pvp_battle["team"][0]],
            "opponent": [pvp_battle["opponent"][0], pvp_battle["opponent"][0]],
        }
        casual_party = {
            "type": "casual2v2",
            "battleTime": "20261203T210500.000Z",
            "team": [pvp_battle["team"][0]],
            "opponent": [pvp_battle["opponent"][0]],
        }
        mock_battles = [pvp_battle, party_2v2, casual_party]

        os.environ["CR_API_KEY"] = "test-key"
        mock_resp = MagicMock(status_code=200)
        mock_resp.json.return_value = mock_battles

        with patch("app.supercell_client.httpx.get", return_value=mock_resp):
            r1 = self.client.get("/api/player/%232pp0u89/battles")
            self.assertEqual(r1.status_code, 200)
            d1 = r1.json()
            self.assertEqual(d1["source"], "live")
            self.assertEqual(d1["matches_analyzed"], 1)
            self.assertEqual(d1["assumption_note"], "Skill-neutral & equal-level deck matchup estimate")

            # Second call hits fresh cache and inserts idempotently (still 1 row in SQLite)
            r2 = self.client.get("/api/player/2PP0U89/battles")
            self.assertEqual(r2.status_code, 200)
            self.assertEqual(r2.json()["source"], "cached")

        init_db()
        conn = get_db()
        try:
            row_count = conn.execute("SELECT COUNT(*) FROM battle_audits").fetchone()[0]
            self.assertEqual(row_count, 1)
        finally:
            conn.close()

    def test_fallback_ordering_live_cached_stale_sample(self):
        sample = json.loads((PROJECT_ROOT / "artifacts" / "sample_player.json").read_text(encoding="utf-8"))

        # 1. No API key + no cache -> sample
        r_sample = self.client.get("/api/player/2PP0U89")
        self.assertEqual(r_sample.status_code, 200)
        self.assertEqual(r_sample.json()["source"], "sample")
        self.assertEqual(len(r_sample.json()["currentDeck"]), 8)

        # 2. Live API key -> live -> fresh cached
        os.environ["CR_API_KEY"] = "test-key"
        ok_resp = MagicMock(status_code=200)
        ok_resp.json.return_value = sample["profile"]
        with patch("app.supercell_client.httpx.get", return_value=ok_resp):
            r_live = self.client.get("/api/player/2PP0U89")
            self.assertEqual(r_live.json()["source"], "live")
            r_cached = self.client.get("/api/player/2PP0U89")
            self.assertEqual(r_cached.json()["source"], "cached")

        # 3. Expire cache TTL and simulate 403 -> stale cache returned as 'cached'
        key = ("profile", "#2PP0U89")
        ts, payload = _cache[key]
        _cache[key] = (ts - (CACHE_FRESH_TTL_SECONDS + 10.0), payload)
        err_resp = MagicMock(status_code=403)
        with patch("app.supercell_client.httpx.get", return_value=err_resp):
            r_stale = self.client.get("/api/player/2PP0U89")
            self.assertEqual(r_stale.status_code, 200)
            self.assertEqual(r_stale.json()["source"], "cached")

        # 4. Clear cache and simulate 403 -> falls back to 'sample' and records sanitized reason
        clear_cache()
        err_resp.text = "Access denied"
        with patch("app.supercell_client.httpx.get", return_value=err_resp):
            r_fallback = self.client.get("/api/player/2PP0U89")
            self.assertEqual(r_fallback.status_code, 200)
            self.assertEqual(r_fallback.json()["source"], "sample")
        health = self.client.get("/health").json()
        self.assertIn("HTTP 403", health["last_fallback_reason"])
        self.assertNotIn("test-key", str(health["last_fallback_reason"]))

    def test_live_calibration_endpoint(self):
        # Empty DB calibration
        r_empty = self.client.get("/api/calibration")
        self.assertEqual(r_empty.status_code, 200)
        self.assertEqual(r_empty.json()["total_audited_battles"], 0)

        # Seed known battle_audits rows
        init_db()
        conn = get_db()
        try:
            seed_rows = [
                ("#2PP0U89", "20261203T100000.000Z", "PvP", "win", "[]", "[]", 0.65, "v1.1-dl3-hybrid", "2026-12-03T10:00:00Z"),
                ("#2PP0U89", "20261203T100500.000Z", "PvP", "loss", "[]", "[]", 0.35, "v1.1-dl3-hybrid", "2026-12-03T10:05:00Z"),
                ("#2PP0U89", "20261203T101000.000Z", "PvP", "win", "[]", "[]", 0.55, "v1.1-dl3-hybrid", "2026-12-03T10:10:00Z"),
                ("#2PP0U89", "20261203T101500.000Z", "PvP", "loss", "[]", "[]", 0.45, "v1.1-dl3-hybrid", "2026-12-03T10:15:00Z"),
            ]
            conn.executemany(
                """
                INSERT INTO battle_audits (
                    player_tag, battle_time, game_mode, result,
                    player_deck_json, opponent_deck_json,
                    predicted_win_prob, model_version, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                seed_rows,
            )
            conn.commit()
        finally:
            conn.close()

        r_cal = self.client.get("/api/calibration")
        self.assertEqual(r_cal.status_code, 200)
        cal = r_cal.json()
        self.assertEqual(cal["total_audited_battles"], 4)
        self.assertAlmostEqual(cal["overall_accuracy"], 1.0, places=4)
        # Brier = mean([0.35^2, 0.35^2, 0.45^2, 0.45^2]) = 0.1625
        self.assertAlmostEqual(cal["overall_brier_score"], 0.1625, places=4)
        bins_by_label = {b["bin_label"]: b for b in cal["bins"]}
        self.assertEqual(bins_by_label["[0.3-0.4]"]["count"], 1)
        self.assertEqual(bins_by_label["[0.3-0.4]"]["empirical_win_rate"], 0.0)
        self.assertEqual(bins_by_label["[0.6-0.7]"]["count"], 1)
        self.assertEqual(bins_by_label["[0.6-0.7]"]["empirical_win_rate"], 1.0)

    def test_sample_does_not_pollute_db_metadata_health_and_security_headers(self):
        # Health & security headers
        r_health = self.client.get("/health")
        self.assertEqual(r_health.status_code, 200)
        h = r_health.json()
        self.assertEqual(h["status"], "ok")
        self.assertTrue(h["model_loaded"])
        self.assertEqual(h["default_source_mode"], "sample")
        self.assertEqual(r_health.headers.get("x-content-type-options"), "nosniff")
        self.assertIn("default-src 'self'", r_health.headers.get("content-security-policy", ""))

        # Sample player & battles must include fetched_at + age_seconds and NOT write to battle_audits
        r_prof = self.client.get("/api/player/2PP0U89")
        self.assertEqual(r_prof.status_code, 200)
        self.assertEqual(r_prof.json()["source"], "sample")
        self.assertIn("fetched_at", r_prof.json())
        self.assertIn("age_seconds", r_prof.json())

        r_bat = self.client.get("/api/player/2PP0U89/battles")
        self.assertEqual(r_bat.status_code, 200)
        b_data = r_bat.json()
        self.assertEqual(b_data["source"], "sample")
        self.assertIn("fetched_at", b_data)
        self.assertIn("age_seconds", b_data)
        self.assertEqual(b_data["matches_analyzed"], 20)
        for battle in b_data["battles"]:
            self.assertIn(
                battle["verdict_tag"],
                {"UPSET_WIN", "EXPECTED_WIN", "TOUGH_LOSS", "EXPECTED_LOSS", "DRAW"},
            )
            self.assertGreaterEqual(battle["predicted_win_prob"], 0.0)
            self.assertLessEqual(battle["predicted_win_prob"], 1.0)

        init_db()
        conn = get_db()
        try:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM battle_audits").fetchone()[0], 0)
            # Test level_matched_only filter in /api/calibration
            conn.execute(
                """
                INSERT INTO battle_audits (
                    player_tag, battle_time, game_mode, result,
                    player_deck_json, opponent_deck_json,
                    predicted_win_prob, level_gap, model_version, created_at
                ) VALUES
                ('#2PP0U89', '20261203T100000.000Z', 'PvP', 'win', '[]', '[]', 0.65, 0.5, 'v1.1-dl3-hybrid', '2026-12-03T10:00:00Z'),
                ('#2PP0U89', '20261203T100500.000Z', 'PvP', 'loss', '[]', '[]', 0.65, 3.0, 'v1.1-dl3-hybrid', '2026-12-03T10:05:00Z')
                """
            )
            conn.commit()
        finally:
            conn.close()

        self.assertEqual(self.client.get("/api/calibration").json()["total_audited_battles"], 2)
        r_lvl = self.client.get("/api/calibration?level_matched_only=true")
        self.assertEqual(r_lvl.status_code, 200)
        self.assertTrue(r_lvl.json()["level_matched_only"])
        self.assertEqual(r_lvl.json()["total_audited_battles"], 1)


if __name__ == "__main__":
    unittest.main()
