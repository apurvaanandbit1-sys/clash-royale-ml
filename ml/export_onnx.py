import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from ml.model import (
    BradleyTerryHead,
    CrossDeckInteractionNet,
    DeckEncoder,
    MatchupModel,
    SkillDifference,
)


class ONNXMatchupModelWrapper(nn.Module):
    """Wrapper around MatchupModel / CrossDeckInteractionNet outputting sigmoid win probabilities."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(
        self,
        p1_deck: torch.Tensor,
        p2_deck: torch.Tensor,
        trophy_diff: torch.Tensor,
        p1_evo_mask: torch.Tensor,
        p2_evo_mask: torch.Tensor,
    ) -> torch.Tensor:
        return torch.sigmoid(self.model(p1_deck, p2_deck, trophy_diff, p1_evo_mask, p2_evo_mask))


def export_onnx(
    ckpt_path: Path | None = None,
    onnx_path: Path | None = None,
    card_lib_path: Path | None = None,
    arch: str = "cross_deck",
):
    artifacts_dir = PROJECT_ROOT / "artifacts"
    card_lib_path = card_lib_path or (artifacts_dir / "card_library.json")
    ckpt_path = ckpt_path or (artifacts_dir / "matchup_model.pt")
    onnx_path = onnx_path or (artifacts_dir / "matchup_model.onnx")

    with open(card_lib_path, "r", encoding="utf-8") as f:
        num_cards = len(json.load(f))

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint missing at {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=torch.device("cpu"))
    state_dict = ckpt.get("model_state", ckpt)

    encoder = DeckEncoder(num_cards=num_cards, embedding_dim=16, hidden_dim=32, projection_dim=16)
    skill = SkillDifference(hidden_dim=8, scaling_factor=0.001)

    if arch == "cross_deck" or any(k.startswith("pair_mlp.") for k in state_dict):
        model: nn.Module = CrossDeckInteractionNet(encoder=encoder, skill=skill, projection_dim=16, pair_hidden_dim=32)
    else:
        head = BradleyTerryHead(projection_dim=16)
        model = MatchupModel(encoder, head, skill)

    model.load_state_dict(state_dict)
    model.eval()

    wrapper = ONNXMatchupModelWrapper(model)
    wrapper.eval()

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    dummy_p1 = torch.zeros((1, 8), dtype=torch.int64)
    dummy_p2 = torch.ones((1, 8), dtype=torch.int64)
    dummy_td = torch.zeros((1, 1), dtype=torch.float32)
    dummy_e1 = torch.zeros((1, 8), dtype=torch.int64)
    dummy_e2 = torch.zeros((1, 8), dtype=torch.int64)

    torch.onnx.export(
        wrapper,
        (dummy_p1, dummy_p2, dummy_td, dummy_e1, dummy_e2),
        str(onnx_path),
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        dynamo=False,
        input_names=["p1_deck", "p2_deck", "trophy_diff", "p1_evo_mask", "p2_evo_mask"],
        output_names=["win_probability"],
        dynamic_axes={
            "p1_deck": {0: "batch_size"},
            "p2_deck": {0: "batch_size"},
            "trophy_diff": {0: "batch_size"},
            "p1_evo_mask": {0: "batch_size"},
            "p2_evo_mask": {0: "batch_size"},
            "win_probability": {0: "batch_size"},
        },
    )

    session = ort.InferenceSession(str(onnx_path))
    input_p1 = np.array([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=np.int64)
    input_p2 = np.array([[8, 9, 10, 11, 12, 13, 14, 15]], dtype=np.int64)
    input_td = np.array([[0.0]], dtype=np.float32)
    input_e1 = np.array([[1, 1, 0, 0, 0, 0, 0, 0]], dtype=np.int64)
    input_e2 = np.array([[1, 0, 0, 0, 0, 0, 0, 0]], dtype=np.int64)

    ort_inputs = {
        "p1_deck": input_p1,
        "p2_deck": input_p2,
        "trophy_diff": input_td,
        "p1_evo_mask": input_e1,
        "p2_evo_mask": input_e2,
    }
    prob_onnx = float(session.run(None, ort_inputs)[0][0][0])
    with torch.no_grad():
        prob_pt = float(
            wrapper(
                torch.tensor(input_p1),
                torch.tensor(input_p2),
                torch.tensor(input_td),
                torch.tensor(input_e1),
                torch.tensor(input_e2),
            ).numpy()[0][0]
        )

    assert abs(prob_onnx - prob_pt) < 1e-5, f"ONNX/PyTorch mismatch: {prob_onnx} vs {prob_pt}"
    print(f"Exported and verified {onnx_path} (diff={abs(prob_onnx - prob_pt):.8e})")


if __name__ == "__main__":
    export_onnx()
