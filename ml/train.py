import argparse
import json
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from ml.model import CrossDeckInteractionNet, DeckEncoder, SkillDifference

DEFAULT_CONFIG = {
    "dataset_path": "data/matches_with_features.parquet",
    "db_path": "data/clashroyale.db",
    "card_library_path": "artifacts/card_library.json",
    "batch_size": 512,
    "augment_prob": 0.5,
    "embedding_dim": 16,
    "pooling_type": "mean",
    "hidden_dim": 32,
    "projection_dim": 16,
    "pair_hidden_dim": 32,
    "dropout": 0.1,
    "use_layernorm": True,
    "init_type": "xavier_uniform",
    "skill_hidden_dim": 8,
    "skill_scaling_factor": 0.001,
    "lr": 0.002,
    "weight_decay": 0.0001,
    "grad_clipping": 1.0,
    "scheduler_patience": 2,
    "scheduler_factor": 0.5,
    "min_lr": 1e-5,
    "early_stopping_patience": 5,
    "early_stopping_min_delta": 0.0001,
    "epochs": 6,
    "seed": 42,
    "checkpoint_dir": "artifacts/checkpoints",
    "metrics_csv": "logs/training_metrics.csv",
    "metrics_json": "logs/training_metrics.json",
}

COMPETITIVE_MODES = {"PvP", "trail", "pathOfLegend", "tournament"}


def load_matches_from_sqlite(db_path: str | Path) -> pd.DataFrame:
    """Extracts match records including battle_mode, evolution IDs, and normalized card levels from SQLite."""
    db_path = Path(db_path)
    if not db_path.exists():
        raise FileNotFoundError(f"SQLite database not found at {db_path}")

    conn = sqlite3.connect(db_path)
    cur = conn.execute(
        "SELECT battle_mode, player_trophies, opponent_trophies, win, battle_time, "
        "player_deck, opponent_deck, raw_battle_json FROM battles"
    )
    records = []
    for mode, pt, ot, win, bt, pd_s, od_s, raw_s in cur:
        b = json.loads(raw_s)
        t_cards = b["team"][0]["cards"]
        o_cards = b["opponent"][0]["cards"]
        p1_evos = sorted(c["id"] for c in t_cards if c.get("evolutionLevel", 0) > 0)
        p2_evos = sorted(c["id"] for c in o_cards if c.get("evolutionLevel", 0) > 0)
        p1_lvls = [14 - (c.get("maxLevel", 14) - c.get("level", 14)) for c in t_cards]
        o1_lvls = [14 - (c.get("maxLevel", 14) - c.get("level", 14)) for c in o_cards]
        records.append({
            "player_deck": pd_s,
            "opponent_deck": od_s,
            "win": int(win),
            "battle_time": bt,
            "battle_mode": mode,
            "player_trophies": int(pt),
            "opponent_trophies": int(ot),
            "p1_evos": json.dumps(p1_evos),
            "p2_evos": json.dumps(p2_evos),
            "p1_avg_level": float(sum(p1_lvls) / len(p1_lvls)),
            "p2_avg_level": float(sum(o1_lvls) / len(o1_lvls)),
        })
    conn.close()
    return pd.DataFrame(records)


def filter_competitive_matches(
    df: pd.DataFrame,
    max_level_diff: float = 1.5,
    min_pvp_trophies: int = 8000,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Filters out noisy party/2v2/0-trophy PvP matches and extreme card-level disparity games.
    Keeps competitive high-ladder PvP (>= min_pvp_trophies) and Path of Legends / tournament games.
    """
    filtered = df.copy()
    n_start = len(filtered)

    if "battle_mode" in filtered.columns:
        mode_mask = filtered["battle_mode"].isin(COMPETITIVE_MODES)
        filtered = filtered.loc[mode_mask].copy()
        n_after_mode = len(filtered)
        # Keep Path of Legend ('trail'/'pathOfLegend'/'tournament') even if startingTrophies==0,
        # but require >= min_pvp_trophies for standard ladder PvP.
        pvp_valid = (filtered["battle_mode"] != "PvP") | (
            (filtered["player_trophies"] >= min_pvp_trophies)
            & (filtered["opponent_trophies"] >= min_pvp_trophies)
        )
        filtered = filtered.loc[pvp_valid].copy()
        n_after_trophy = len(filtered)
    else:
        n_after_mode = n_start
        trophy_mask = (filtered["player_trophies"] >= min_pvp_trophies) & (
            filtered["opponent_trophies"] >= min_pvp_trophies
        )
        filtered = filtered.loc[trophy_mask].copy()
        n_after_trophy = len(filtered)

    if "p1_avg_level" in filtered.columns and "p2_avg_level" in filtered.columns:
        lvl_diff = (filtered["p1_avg_level"] - filtered["p2_avg_level"]).abs()
        filtered = filtered.loc[lvl_diff <= max_level_diff].copy()
    n_after_level = len(filtered)

    # Drop exact mirror decks & duplicate battle records
    filtered = filtered.loc[filtered["player_deck"] != filtered["opponent_deck"]].copy()
    filtered = filtered.drop_duplicates(subset=["battle_time", "player_deck", "opponent_deck"]).reset_index(drop=True)
    n_final = len(filtered)

    if verbose:
        print(f"Filter audit | Start: {n_start:,} -> Competitive modes: {n_after_mode:,} "
              f"-> Trophy filter: {n_after_trophy:,} -> Level parity (|dLvl|<={max_level_diff}): {n_after_level:,} "
              f"-> Non-mirror deduped: {n_final:,}")
    return filtered


class ClashRoyaleDataset(Dataset):
    """PyTorch Dataset for Clash Royale match prediction with validation, Evo masks, and symmetry augmentation."""

    def __init__(
        self,
        df: pd.DataFrame,
        card_library_path: str | Path,
        augment: bool = False,
        augment_prob: float = 0.5,
    ):
        self.augment = augment
        self.augment_prob = augment_prob
        self.card_library_path = Path(card_library_path)
        if not self.card_library_path.exists():
            raise FileNotFoundError(f"Card library not found at: {self.card_library_path}")

        with open(self.card_library_path, "r", encoding="utf-8") as f:
            cards_data = json.load(f)

        sorted_card_ids = sorted(list(cards_data.keys()))
        self.card_to_idx = {str(cid): idx for idx, cid in enumerate(sorted_card_ids)}
        self.df = self._validate_and_clean(df)
        self.targets = torch.tensor(self.df["win"].values, dtype=torch.float32)

        has_evos = "p1_evos" in self.df.columns and "p2_evos" in self.df.columns
        p1_idx_list, p2_idx_list = [], []
        p1_evo_list, p2_evo_list = [], []

        for row in self.df.itertuples():
            p1_raw = json.loads(row.player_deck)
            p2_raw = json.loads(row.opponent_deck)
            p1_idx_list.append([self.card_to_idx[str(c)] for c in p1_raw])
            p2_idx_list.append([self.card_to_idx[str(c)] for c in p2_raw])

            if has_evos:
                e1_set = set(json.loads(row.p1_evos)) if isinstance(row.p1_evos, str) else set(row.p1_evos)
                e2_set = set(json.loads(row.p2_evos)) if isinstance(row.p2_evos, str) else set(row.p2_evos)
                p1_evo_list.append([1 if c in e1_set else 0 for c in p1_raw])
                p2_evo_list.append([1 if c in e2_set else 0 for c in p2_raw])
            else:
                p1_evo_list.append([0] * 8)
                p2_evo_list.append([0] * 8)

        self.p1_decks = torch.tensor(p1_idx_list, dtype=torch.long)
        self.p2_decks = torch.tensor(p2_idx_list, dtype=torch.long)
        self.p1_evo_masks = torch.tensor(p1_evo_list, dtype=torch.long)
        self.p2_evo_masks = torch.tensor(p2_evo_list, dtype=torch.long)
        self.p1_trophies = (
            self.df["player_trophies"].values if "player_trophies" in self.df.columns else np.zeros(len(self.df))
        )
        self.p2_trophies = (
            self.df["opponent_trophies"].values if "opponent_trophies" in self.df.columns else np.zeros(len(self.df))
        )

    def _validate_and_clean(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            raise ValueError("Input dataframe is empty!")
        for col in ["player_deck", "opponent_deck", "win"]:
            if col not in df.columns:
                raise ValueError(f"Required column '{col}' is missing from the dataset!")

        cleaned_rows = []
        for idx, row in enumerate(df.itertuples()):
            if pd.isnull(row.win) or int(row.win) not in [0, 1]:
                raise ValueError(f"Row {idx}: Invalid winner label '{row.win}' (must be 0 or 1)!")
            if "player_trophies" in df.columns and (pd.isnull(row.player_trophies) or row.player_trophies < 0):
                raise ValueError(f"Row {idx}: Invalid player trophy value '{row.player_trophies}'!")
            if "opponent_trophies" in df.columns and (pd.isnull(row.opponent_trophies) or row.opponent_trophies < 0):
                raise ValueError(f"Row {idx}: Invalid opponent trophy value '{row.opponent_trophies}'!")

            try:
                p1_deck = json.loads(row.player_deck)
                p2_deck = json.loads(row.opponent_deck)
            except Exception as e:
                raise ValueError(f"Row {idx}: Failed to parse JSON deck strings. Error: {e}")

            if len(p1_deck) != 8 or len(p2_deck) != 8:
                raise ValueError(f"Row {idx}: Decks must contain exactly 8 cards.")
            if len(set(p1_deck)) != 8 or len(set(p2_deck)) != 8:
                raise ValueError(f"Row {idx}: Duplicate cards detected in deck.")

            for card in p1_deck + p2_deck:
                if str(card) not in self.card_to_idx:
                    raise ValueError(f"Row {idx}: Card ID '{card}' is missing from card library!")

            cleaned_rows.append(row._asdict())

        return pd.DataFrame(cleaned_rows)

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int) -> dict:
        p1, p2 = self.p1_decks[idx], self.p2_decks[idx]
        e1, e2 = self.p1_evo_masks[idx], self.p2_evo_masks[idx]
        t_diff = float(self.p1_trophies[idx] - self.p2_trophies[idx])
        target = float(self.targets[idx])

        if self.augment and (np.random.rand() < self.augment_prob):
            p1, p2 = p2, p1
            e1, e2 = e2, e1
            t_diff = -t_diff
            target = 1.0 - target

        return {
            "p1_deck": p1,
            "p2_deck": p2,
            "p1_evo_mask": e1,
            "p2_evo_mask": e2,
            "trophy_diff": torch.tensor([t_diff], dtype=torch.float32),
            "target": torch.tensor([target], dtype=torch.float32),
        }


def get_dataloaders(
    df: pd.DataFrame,
    card_library_path: str | Path,
    batch_size: int = 256,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    augment_prob: float = 0.5,
    num_workers: int = 0,
    pin_memory: bool = True,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Chronological 70/15/15 train/val/test split with symmetry augmentation on train only."""
    df_sorted = df.sort_values(by="battle_time", ascending=True).reset_index(drop=True) if "battle_time" in df.columns else df.copy()
    n = len(df_sorted)
    train_end = int(n * (1.0 - val_ratio - test_ratio))
    val_end = train_end + int(n * val_ratio)

    train_ds = ClashRoyaleDataset(df_sorted.iloc[:train_end].reset_index(drop=True), card_library_path, augment=True, augment_prob=augment_prob)
    val_ds = ClashRoyaleDataset(df_sorted.iloc[train_end:val_end].reset_index(drop=True), card_library_path, augment=False)
    test_ds = ClashRoyaleDataset(df_sorted.iloc[val_end:].reset_index(drop=True), card_library_path, augment=False)

    g = torch.Generator()
    g.manual_seed(seed)

    def seed_worker(_worker_id):
        np.random.seed(torch.initial_seed() % 2**32)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory, worker_init_fn=seed_worker, generator=g)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
    return train_loader, val_loader, test_loader


class EarlyStopping:
    def __init__(self, patience: int = 5, min_delta: float = 0.0001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss: float):
        if self.best_loss is None or val_loss <= self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True


class CheckpointManager:
    def __init__(self, checkpoint_dir: str | Path):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def save_checkpoint(self, model, optimizer, scheduler, epoch: int, metrics: dict, config: dict, seed: int, name: str = "latest.pt"):
        state = {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict() if scheduler else None,
            "epoch": epoch,
            "metrics": metrics,
            "config": config,
            "seed": seed,
        }
        torch.save(state, self.checkpoint_dir / name)

    def load_checkpoint(self, filepath: str | Path, model, optimizer=None, scheduler=None) -> dict:
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"Checkpoint not found at: {filepath}")
        state = torch.load(filepath, map_location=torch.device("cpu"))
        model.load_state_dict(state["model_state"])
        if optimizer and "optimizer_state" in state:
            optimizer.load_state_dict(state["optimizer_state"])
        if scheduler and state.get("scheduler_state") is not None:
            scheduler.load_state_dict(state["scheduler_state"])
        return {"epoch": state["epoch"], "metrics": state["metrics"], "config": state["config"], "seed": state["seed"]}


class MetricsLogger:
    def __init__(self, csv_path: str | Path, json_path: str | Path):
        self.csv_path = Path(csv_path)
        self.json_path = Path(json_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.json_path.parent.mkdir(parents=True, exist_ok=True)
        self.records = []

    def log_epoch(self, epoch: int, metrics: dict):
        self.records.append({"epoch": epoch, **metrics})
        pd.DataFrame(self.records).to_csv(self.csv_path, index=False)
        with open(self.json_path, "w", encoding="utf-8") as f:
            json.dump(self.records, f, indent=4)


class Trainer:
    def __init__(self, model, train_loader, val_loader, criterion, optimizer, scheduler, checkpoint_manager, logger, early_stopping, config: dict, seed: int):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.checkpoint_manager = checkpoint_manager
        self.logger = logger
        self.early_stopping = early_stopping
        self.config = config
        self.seed = seed
        self.best_val_loss = float("inf")

    def train_epoch(self) -> tuple[float, float]:
        self.model.train()
        total_loss, total_grad_norm, batches = 0.0, 0.0, 0
        grad_clip = self.config.get("optimizer", {}).get("grad_clipping", self.config.get("grad_clipping"))

        for batch in self.train_loader:
            self.optimizer.zero_grad()
            out = self.model(
                batch["p1_deck"],
                batch["p2_deck"],
                batch["trophy_diff"],
                batch["p1_evo_mask"],
                batch["p2_evo_mask"],
            )
            loss = self.criterion(out, batch["target"])
            loss.backward()
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
            grad_norm = sum(p.grad.detach().data.norm().item() ** 2 for p in self.model.parameters() if p.grad is not None) ** 0.5
            self.optimizer.step()
            total_loss += loss.item()
            total_grad_norm += grad_norm
            batches += 1

        return total_loss / batches, total_grad_norm / batches

    def val_epoch(self) -> dict:
        self.model.eval()
        total_loss, batches = 0.0, 0
        all_targets, all_probs = [], []

        with torch.no_grad():
            for batch in self.val_loader:
                out = self.model(
                    batch["p1_deck"],
                    batch["p2_deck"],
                    batch["trophy_diff"],
                    batch["p1_evo_mask"],
                    batch["p2_evo_mask"],
                )
                total_loss += self.criterion(out, batch["target"]).item()
                all_targets.append(batch["target"].cpu().numpy())
                all_probs.append(torch.sigmoid(out).cpu().numpy())
                batches += 1

        y_true = np.vstack(all_targets).squeeze()
        y_prob = np.vstack(all_probs).squeeze()
        return {
            "loss": total_loss / batches,
            "accuracy": float(accuracy_score(y_true, (y_prob >= 0.5).astype(float))),
            "roc_auc": float(roc_auc_score(y_true, y_prob)),
            "brier_score": float(brier_score_loss(y_true, y_prob)),
        }

    def fit(self, num_epochs: int, start_epoch: int = 1) -> dict:
        best_metrics = {}
        for epoch in range(start_epoch, num_epochs + 1):
            t0 = time.time()
            train_loss, grad_norm = self.train_epoch()
            val_metrics = self.val_epoch()
            epoch_time = time.time() - t0
            curr_lr = self.optimizer.param_groups[0]["lr"]

            epoch_metrics = {
                "train_loss": train_loss,
                "val_loss": val_metrics["loss"],
                "val_accuracy": val_metrics["accuracy"],
                "val_roc_auc": val_metrics["roc_auc"],
                "val_brier_score": val_metrics["brier_score"],
                "learning_rate": curr_lr,
                "grad_norm": grad_norm,
                "epoch_time_seconds": epoch_time,
            }
            self.logger.log_epoch(epoch, epoch_metrics)

            if self.scheduler:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_metrics["loss"])
                else:
                    self.scheduler.step()

            print(
                f"Epoch {epoch:02d} | Train Loss: {train_loss:.4f} | Val Loss: {val_metrics['loss']:.4f} | "
                f"Val Acc: {val_metrics['accuracy']:.4f} | LR: {curr_lr:.6f} | Time: {epoch_time:.1f}s"
            )

            if val_metrics["loss"] < self.best_val_loss:
                self.best_val_loss = val_metrics["loss"]
                best_metrics = {**epoch_metrics, "best_epoch": epoch}
                self.checkpoint_manager.save_checkpoint(
                    self.model, self.optimizer, self.scheduler, epoch, val_metrics, self.config, self.seed, name="best_validation.pt"
                )
            self.checkpoint_manager.save_checkpoint(
                self.model, self.optimizer, self.scheduler, epoch, val_metrics, self.config, self.seed, name="latest.pt"
            )

            self.early_stopping(val_metrics["loss"])
            if self.early_stopping.early_stop:
                print(f"Early stopping triggered at epoch {epoch}")
                break

        return best_metrics


def main():
    parser = argparse.ArgumentParser(description="Train Evo-Aware CrossDeckInteractionNet")
    parser.add_argument("--db", type=str, default=DEFAULT_CONFIG["db_path"])
    parser.add_argument("--epochs", type=int, default=DEFAULT_CONFIG["epochs"])
    parser.add_argument("--max-level-diff", type=float, default=1.5)
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()

    cfg = DEFAULT_CONFIG
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])

    db_file = PROJECT_ROOT / args.db
    raw_df = load_matches_from_sqlite(db_file) if db_file.exists() else pd.read_parquet(PROJECT_ROOT / cfg["dataset_path"])
    df = filter_competitive_matches(raw_df, max_level_diff=args.max_level_diff, verbose=True)

    card_lib_path = PROJECT_ROOT / cfg["card_library_path"]
    with open(card_lib_path, "r", encoding="utf-8") as f:
        num_cards = len(json.load(f))

    train_ldr, val_ldr, _test_ldr = get_dataloaders(
        df=df,
        card_library_path=card_lib_path,
        batch_size=cfg["batch_size"],
        seed=cfg["seed"],
        augment_prob=cfg["augment_prob"],
        pin_memory=False,
    )

    encoder = DeckEncoder(
        num_cards=num_cards,
        embedding_dim=cfg["embedding_dim"],
        pooling_type=cfg["pooling_type"],
        hidden_dim=cfg["hidden_dim"],
        projection_dim=cfg["projection_dim"],
        dropout=cfg["dropout"],
        use_layernorm=cfg["use_layernorm"],
        init_type=cfg["init_type"],
    )
    skill = SkillDifference(hidden_dim=cfg["skill_hidden_dim"], scaling_factor=cfg["skill_scaling_factor"])
    model = CrossDeckInteractionNet(
        encoder=encoder,
        skill=skill,
        projection_dim=cfg["projection_dim"],
        pair_hidden_dim=cfg["pair_hidden_dim"],
        dropout=cfg["dropout"],
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=cfg["scheduler_patience"], factor=cfg["scheduler_factor"], min_lr=cfg["min_lr"]
    )

    c_manager = CheckpointManager(PROJECT_ROOT / cfg["checkpoint_dir"])
    logger = MetricsLogger(PROJECT_ROOT / cfg["metrics_csv"], PROJECT_ROOT / cfg["metrics_json"])
    early_stop = EarlyStopping(patience=cfg["early_stopping_patience"], min_delta=cfg["early_stopping_min_delta"])

    trainer = Trainer(model, train_ldr, val_ldr, nn.BCEWithLogitsLoss(), optimizer, scheduler, c_manager, logger, early_stop, cfg, cfg["seed"])

    start_epoch = 1
    if args.resume:
        start_epoch = c_manager.load_checkpoint(args.resume, model, optimizer, scheduler)["epoch"] + 1

    trainer.fit(num_epochs=args.epochs, start_epoch=start_epoch)


if __name__ == "__main__":
    main()
