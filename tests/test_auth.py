import json
import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import jwt
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from app.auth import JWT_ALGORITHM, get_jwt_secret, limiter
from app.main import app


class TestAuthAndSavedDecks(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "test_auth.db"
        self.prev_db_env = os.environ.get("APP_DB_PATH")
        os.environ["APP_DB_PATH"] = str(self.db_path)
        self.prev_limiter_enabled = limiter.enabled
        limiter.enabled = False
        self.client = TestClient(app)

        card_lib = json.loads((PROJECT_ROOT / "artifacts" / "card_library.json").read_text(encoding="utf-8"))
        self.sample_deck = [int(k) for k in list(card_lib.keys())[:8]]

    def tearDown(self):
        limiter.enabled = self.prev_limiter_enabled
        if self.prev_db_env is not None:
            os.environ["APP_DB_PATH"] = self.prev_db_env
        else:
            os.environ.pop("APP_DB_PATH", None)
        self.tmpdir.cleanup()

    def _register(self, email: str, password: str = "secret123", tag: str | None = None):
        payload = {"email": email, "password": password}
        if tag is not None:
            payload["cr_player_tag"] = tag
        return self.client.post("/api/auth/register", json=payload)

    def test_register_login_and_validation(self):
        # Password bounds (<6 and >64)
        self.assertEqual(self._register("a@test.com", "12345").status_code, 422)
        self.assertEqual(self._register("a@test.com", "x" * 65).status_code, 422)

        # Invalid CR tag
        self.assertEqual(self._register("a@test.com", "secret123", "BAD!TAG").status_code, 400)

        # Valid registration with normalized tag
        r = self._register("  User@Example.COM ", "secret123", " #2pp0u89 ")
        self.assertEqual(r.status_code, 201)
        data = r.json()
        self.assertEqual(data["user"]["email"], "user@example.com")
        self.assertEqual(data["user"]["cr_player_tag"], "#2PP0U89")
        self.assertNotIn("password_hash", data["user"])

        # Case-insensitive duplicate email -> 409
        r_dup = self._register("user@example.com", "secret123")
        self.assertEqual(r_dup.status_code, 409)

        # Login success, wrong password, unknown email
        r_ok = self.client.post("/api/auth/login", json={"email": "USER@example.com", "password": "secret123"})
        self.assertEqual(r_ok.status_code, 200)
        self.assertIn("access_token", r_ok.json())

        self.assertEqual(
            self.client.post("/api/auth/login", json={"email": "user@example.com", "password": "wrongpw"}).status_code,
            401,
        )
        self.assertEqual(
            self.client.post("/api/auth/login", json={"email": "nobody@example.com", "password": "secret123"}).status_code,
            401,
        )

    def test_me_token_security(self):
        r = self._register("me@example.com", "secret123")
        token = r.json()["access_token"]
        user_id = r.json()["user"]["id"]

        # Valid token
        r_me = self.client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
        self.assertEqual(r_me.status_code, 200)
        self.assertEqual(r_me.json()["user"]["email"], "me@example.com")

        # Missing token
        self.assertEqual(self.client.get("/api/auth/me").status_code, 401)

        # Tampered token
        self.assertEqual(
            self.client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}tampered"}).status_code,
            401,
        )

        # Expired token
        expired_tok = jwt.encode(
            {"sub": str(user_id), "exp": datetime.now(timezone.utc) - timedelta(minutes=5)},
            get_jwt_secret(),
            algorithm=JWT_ALGORITHM,
        )
        self.assertEqual(
            self.client.get("/api/auth/me", headers={"Authorization": f"Bearer {expired_tok}"}).status_code,
            401,
        )

    def test_tag_update_and_saved_decks_crud_and_isolation(self):
        tok_a = self._register("usera@example.com", "secret123").json()["access_token"]
        tok_b = self._register("userb@example.com", "secret123").json()["access_token"]
        hdr_a = {"Authorization": f"Bearer {tok_a}"}
        hdr_b = {"Authorization": f"Bearer {tok_b}"}

        # Update tag
        r_tag = self.client.patch("/api/auth/tag", json={"cr_player_tag": "pylq028"}, headers=hdr_a)
        self.assertEqual(r_tag.status_code, 200)
        self.assertEqual(r_tag.json()["cr_player_tag"], "#PYLQ028")

        # Invalid deck (wrong length, unknown card, evo not subset)
        self.assertEqual(
            self.client.post("/api/auth/decks", json={"name": "Bad", "card_ids": self.sample_deck[:7]}, headers=hdr_a).status_code,
            400,
        )
        self.assertEqual(
            self.client.post("/api/auth/decks", json={"name": "BadID", "card_ids": self.sample_deck[:7] + [99999999]}, headers=hdr_a).status_code,
            400,
        )
        self.assertEqual(
            self.client.post(
                "/api/auth/decks",
                json={"name": "BadEvo", "card_ids": self.sample_deck, "evo_ids": [99999999]},
                headers=hdr_a,
            ).status_code,
            400,
        )

        # Save 20 decks (cap check on 21st)
        created_ids = []
        for i in range(20):
            r_save = self.client.post(
                "/api/auth/decks",
                json={"name": f"Deck {i}", "card_ids": self.sample_deck, "evo_ids": self.sample_deck[:2]},
                headers=hdr_a,
            )
            self.assertEqual(r_save.status_code, 201)
            created_ids.append(r_save.json()["id"])

        r_cap = self.client.post(
            "/api/auth/decks",
            json={"name": "Deck 21", "card_ids": self.sample_deck, "evo_ids": []},
            headers=hdr_a,
        )
        self.assertEqual(r_cap.status_code, 400)

        # Cross-user isolation: User B cannot delete User A's deck
        r_cross = self.client.delete(f"/api/auth/decks/{created_ids[0]}", headers=hdr_b)
        self.assertEqual(r_cross.status_code, 404)

        # User A can delete their own deck
        r_del = self.client.delete(f"/api/auth/decks/{created_ids[0]}", headers=hdr_a)
        self.assertEqual(r_del.status_code, 200)
        self.assertTrue(r_del.json()["deleted"])


if __name__ == "__main__":
    unittest.main()
