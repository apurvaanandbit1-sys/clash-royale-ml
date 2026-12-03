import json
import sys
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from app.main import app


class TestMatchupAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_health_endpoint(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "ok")
        self.assertTrue(data["onnx_model_loaded"])

    def test_predict_endpoint_and_cache(self):
        deck_a = [26000000, 26000001, 26000002, 26000003, 26000004, 26000005, 26000006, 26000007]
        deck_b = [26000008, 26000009, 26000010, 26000011, 26000012, 26000013, 26000014, 26000015]
        payload = {"p1_deck": deck_a, "p2_deck": deck_b, "trophy_diff": 0.0}

        resp1 = self.client.post("/predict", json=payload)
        self.assertEqual(resp1.status_code, 200)
        data1 = resp1.json()
        self.assertIn("win_probability", data1)
        self.assertIn(
            data1["categorical_band"],
            [
                "Decisively Favored",
                "Slightly Favored",
                "Even Matchup",
                "Slightly Unfavored",
                "Decisively Unfavored",
            ],
        )
        self.assertFalse(data1["cached"])

        resp2 = self.client.post("/predict", json=payload)
        self.assertEqual(resp2.status_code, 200)
        data2 = resp2.json()
        self.assertTrue(data2["cached"])
        self.assertEqual(data1["win_probability"], data2["win_probability"])

    def test_cards_and_famous_decks(self):
        cards_resp = self.client.get("/api/cards")
        self.assertEqual(cards_resp.status_code, 200)
        self.assertGreater(len(cards_resp.json()), 100)

        decks_resp = self.client.get("/api/famous-decks")
        self.assertEqual(decks_resp.status_code, 200)
        self.assertGreater(len(decks_resp.json()), 0)

    def test_coach_endpoint(self):
        deck = [26000000, 26000001, 26000002, 26000003, 26000004, 26000005, 26000006, 26000007]
        resp = self.client.post("/api/coach/chat", json={"message": "Evaluate my deck", "deck": deck, "evos": []})
        self.assertEqual(resp.status_code, 200)
        self.assertIn("response", resp.json())

    def test_embeddings_endpoint(self):
        response = self.client.get("/embeddings")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["projection_method"], "t-SNE")
        self.assertGreater(data["num_cards"], 0)
        self.assertIn("coordinates", data)

    def test_exact_symmetry_and_mirror_with_evos(self):
        decks = {d["id"]: d for d in json.loads((PROJECT_ROOT / "artifacts" / "famous_decks.json").read_text(encoding="utf-8"))}
        a = decks["lavaloon_classic"]
        b = decks["hog_2_6_classic"]

        resp_ab = self.client.post("/predict", json={
            "p1_deck": a["card_ids"],
            "p2_deck": b["card_ids"],
            "p1_evos": a.get("evo_ids", []),
            "p2_evos": b.get("evo_ids", []),
            "trophy_diff": 0.0,
        })
        resp_ba = self.client.post("/predict", json={
            "p1_deck": b["card_ids"],
            "p2_deck": a["card_ids"],
            "p1_evos": b.get("evo_ids", []),
            "p2_evos": a.get("evo_ids", []),
            "trophy_diff": 0.0,
        })
        self.assertEqual(resp_ab.status_code, 200)
        self.assertEqual(resp_ba.status_code, 200)
        p_ab = resp_ab.json()["win_probability"]
        p_ba = resp_ba.json()["win_probability"]
        self.assertAlmostEqual(p_ab + p_ba, 1.0, places=6)

        resp_aa = self.client.post("/predict", json={
            "p1_deck": a["card_ids"],
            "p2_deck": a["card_ids"],
            "p1_evos": a.get("evo_ids", []),
            "p2_evos": a.get("evo_ids", []),
            "trophy_diff": 0.0,
        })
        self.assertEqual(resp_aa.status_code, 200)
        self.assertAlmostEqual(resp_aa.json()["win_probability"], 0.5, places=6)

    def test_domain_hard_counter_sanity(self):
        decks = {d["id"]: d for d in json.loads((PROJECT_ROOT / "artifacts" / "famous_decks.json").read_text(encoding="utf-8"))}

        lavaloon = decks["lavaloon_classic"]
        hog26 = decks["hog_2_6_classic"]
        resp_ll = self.client.post("/predict", json={
            "p1_deck": lavaloon["card_ids"],
            "p2_deck": hog26["card_ids"],
            "p1_evos": lavaloon.get("evo_ids", []),
            "p2_evos": hog26.get("evo_ids", []),
            "trophy_diff": 0.0,
        })
        self.assertEqual(resp_ll.status_code, 200)
        self.assertGreater(resp_ll.json()["win_probability"], 0.62)

        pekka_bs = decks["pekka_bridge_spam_classic"]
        golem = decks["golem_night_witch_classic"]
        resp_pg = self.client.post("/predict", json={
            "p1_deck": pekka_bs["card_ids"],
            "p2_deck": golem["card_ids"],
            "p1_evos": pekka_bs.get("evo_ids", []),
            "p2_evos": golem.get("evo_ids", []),
            "trophy_diff": 0.0,
        })
        self.assertEqual(resp_pg.status_code, 200)
        self.assertGreater(resp_pg.json()["win_probability"], 0.58)


if __name__ == "__main__":
    unittest.main()
