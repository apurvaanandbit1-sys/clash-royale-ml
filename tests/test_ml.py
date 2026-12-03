import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from ml.baselines import LogisticRegressionModel, RandomForestModel, evaluate_calibration
from ml.collect import BattleParser, Database
from ml.model import BradleyTerryHead, CrossDeckInteractionNet, DeckEncoder, MatchupModel, SkillDifference
from ml.train import ClashRoyaleDataset, filter_competitive_matches, get_dataloaders


class TestMatchupModel(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.num_cards = 100
        self.encoder = DeckEncoder(num_cards=self.num_cards, pooling_type="mean", projection_dim=16)
        self.head = BradleyTerryHead(projection_dim=16)
        self.skill = SkillDifference(hidden_dim=8, scaling_factor=0.001)
        self.model = MatchupModel(self.encoder, self.head, self.skill)
        self.model.eval()

    def test_permutation_invariance(self):
        deck = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7]])
        shuffled = torch.tensor([[7, 2, 5, 0, 6, 1, 4, 3]])
        with torch.no_grad():
            np.testing.assert_allclose(
                self.encoder(deck).numpy(),
                self.encoder(shuffled).numpy(),
                rtol=1e-6,
                atol=1e-6,
            )

    def test_identity_exactly_half(self):
        decks = torch.randint(0, self.num_cards, (5, 8))
        probs = self.model.predict_intrinsic(decks, decks).detach().numpy()
        np.testing.assert_allclose(probs, 0.5, rtol=1e-6, atol=1e-6)

    def test_antisymmetry_sum_rule(self):
        deck_a = torch.randint(0, self.num_cards, (10, 8))
        deck_b = torch.randint(0, self.num_cards, (10, 8))
        p_ab = self.model.predict_intrinsic(deck_a, deck_b).detach().numpy()
        p_ba = self.model.predict_intrinsic(deck_b, deck_a).detach().numpy()
        np.testing.assert_allclose(p_ab + p_ba, 1.0, rtol=1e-6, atol=1e-6)

        td = torch.randn(10, 1) * 500.0
        p_ab_s = self.model.predict_proba(deck_a, deck_b, td).detach().numpy()
        p_ba_s = self.model.predict_proba(deck_b, deck_a, -td).detach().numpy()
        np.testing.assert_allclose(p_ab_s + p_ba_s, 1.0, rtol=1e-5, atol=1e-5)

    def test_numerical_stability(self):
        deck_a = torch.randint(0, self.num_cards, (1, 8))
        deck_b = torch.randint(0, self.num_cards, (1, 8))
        for td_val in (1e6, -1e6):
            p = self.model.predict_proba(deck_a, deck_b, torch.tensor([[td_val]], dtype=torch.float32)).item()
            self.assertFalse(np.isnan(p))
            self.assertTrue(0.0 <= p <= 1.0)

    def test_cross_deck_interaction_evo_symmetry(self):
        cross = CrossDeckInteractionNet(
            encoder=DeckEncoder(num_cards=self.num_cards, projection_dim=16),
            skill=SkillDifference(hidden_dim=8, scaling_factor=0.001),
            projection_dim=16,
            pair_hidden_dim=32,
        )
        cross.eval()
        deck_a = torch.randint(0, self.num_cards, (4, 8))
        deck_b = torch.randint(0, self.num_cards, (4, 8))
        evo_a = torch.tensor([[1, 1, 0, 0, 0, 0, 0, 0]] * 4, dtype=torch.long)
        evo_b = torch.tensor([[1, 0, 0, 0, 0, 0, 0, 0]] * 4, dtype=torch.long)

        p_aa = cross.predict_intrinsic(deck_a, deck_a, evo_a, evo_a).detach().numpy()
        np.testing.assert_allclose(p_aa, 0.5, rtol=1e-6, atol=1e-6)

        p_ab = cross.predict_intrinsic(deck_a, deck_b, evo_a, evo_b).detach().numpy()
        p_ba = cross.predict_intrinsic(deck_b, deck_a, evo_b, evo_a).detach().numpy()
        np.testing.assert_allclose(p_ab + p_ba, 1.0, rtol=1e-6, atol=1e-6)


class TestDataAndBaselines(unittest.TestCase):
    def test_dataset_and_chronological_split(self):
        card_lib_path = PROJECT_ROOT / "artifacts" / "card_library.json"
        with open(card_lib_path, "r", encoding="utf-8") as f:
            cids = [int(k) for k in list(json.load(f).keys())[:16]]

        rows = []
        for i in range(20):
            rows.append({
                "player_deck": json.dumps(cids[:8]),
                "opponent_deck": json.dumps(cids[8:16]),
                "win": i % 2,
                "battle_time": f"20260101T0000{i:02d}.000Z",
                "player_trophies": 9000 + i,
                "opponent_trophies": 9000,
            })
        df = pd.DataFrame(rows)
        ds = ClashRoyaleDataset(df, card_lib_path, augment=False)
        self.assertEqual(len(ds), 20)

        train_ldr, val_ldr, test_ldr = get_dataloaders(df, card_lib_path, batch_size=4)
        self.assertGreater(len(train_ldr.dataset), len(val_ldr.dataset))
        self.assertGreater(len(test_ldr.dataset), 0)

    def test_baselines_and_calibration(self):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(60, 10))
        y = (X[:, 0] > 0).astype(int)
        for model in (LogisticRegressionModel(), RandomForestModel(n_estimators=10, max_depth=3)):
            model.fit(X[:40], y[:40])
            metrics = model.evaluate(X[40:], y[40:])
            self.assertIn("roc_auc", metrics)
            self.assertIn("brier_score", metrics)
        cal = evaluate_calibration(y, np.clip(0.5 + 0.2 * X[:, 0], 0.01, 0.99))
        self.assertIn("ece", cal)


class TestCollectorStorage(unittest.TestCase):
    def test_battle_parser_and_sqlite_roundtrip(self):
        sample_battle = {
            "battleTime": "20260101T120000.000Z",
            "type": "PvP",
            "team": [{"tag": "#P1", "name": "Alice", "startingTrophies": 9000, "crowns": 2, "cards": [{"id": i, "level": 14} for i in range(8)]}],
            "opponent": [{"tag": "#P2", "name": "Bob", "startingTrophies": 8900, "crowns": 1, "cards": [{"id": i + 8, "level": 14} for i in range(8)]}],
        }
        parsed = BattleParser.parse(sample_battle)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["win"], 1)

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            with Database(db_path) as db:
                db.insert_battle(parsed)
                db.insert_battle(parsed)  # deduplicated by primary key
                self.assertEqual(db.count_battles(), 1)


if __name__ == "__main__":
    unittest.main()
