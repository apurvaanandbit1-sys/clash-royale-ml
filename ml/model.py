import torch
import torch.nn as nn
import torch.nn.init as init


class DeckEncoder(nn.Module):
    """
    Permutation-invariant PyTorch module for encoding Clash Royale decks.
    Supports optional per-card binary Evolution indicators (evo_mask [Batch, 8]).
    Pipeline:
      Card IDs [Batch, 8] + optional Evo Mask [Batch, 8]
        -> Card Embedding + Evo Embedding [Batch, 8, EmbeddingDim]
        -> Shared Card Projection MLP [Batch, 8, ProjectionDim]
        -> Symmetric Pooling (Mean/Sum) [Batch, ProjectionDim]
    """

    def __init__(
        self,
        num_cards: int,
        embedding_dim: int = 16,
        pooling_type: str = "mean",
        hidden_dim: int = 32,
        projection_dim: int = 16,
        dropout: float = 0.1,
        use_layernorm: bool = True,
        init_type: str = "xavier_uniform",
    ):
        super().__init__()
        self.pooling_type = pooling_type.lower()
        if self.pooling_type not in ["mean", "sum"]:
            raise ValueError(f"Unsupported pooling type: {pooling_type}. Choose 'mean' or 'sum'.")

        self.embeddings = nn.Embedding(num_cards, embedding_dim)
        # Index 0 = base card, Index 1 = evolved card
        self.evo_embeddings = nn.Embedding(2, embedding_dim)
        nn.init.zeros_(self.evo_embeddings.weight[0])
        nn.init.normal_(self.evo_embeddings.weight[1], mean=0.0, std=0.05)

        if init_type == "xavier_uniform":
            init.xavier_uniform_(self.embeddings.weight)
        elif init_type == "xavier_normal":
            init.xavier_normal_(self.embeddings.weight)
        else:
            raise ValueError(f"Unsupported initialization type: {init_type}")

        layers = [nn.Linear(embedding_dim, hidden_dim)]
        if use_layernorm:
            layers.append(nn.LayerNorm(hidden_dim))
        layers.extend([
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, projection_dim),
        ])
        self.shared_mlp = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        for module in self.shared_mlp.modules():
            if isinstance(module, nn.Linear):
                init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    init.zeros_(module.bias)

    def forward(self, x: torch.Tensor, evo_mask: torch.Tensor | None = None) -> torch.Tensor:
        emb = self.embeddings(x)
        if evo_mask is not None:
            emb = emb + self.evo_embeddings(evo_mask.long())
        proj = self.shared_mlp(emb)
        if self.pooling_type == "mean":
            return proj.mean(dim=1)
        return proj.sum(dim=1)


class BradleyTerryHead(nn.Module):
    """
    Antisymmetric interaction head for Bradley-Terry comparison.
    Computes theta(A, B) = v_A^T W v_B where W = M - M^T is skew-symmetric.
    Enforces P(A, A) = 0.5 and P(A, B) + P(B, A) = 1.0 by design.
    """

    def __init__(self, projection_dim: int, init_scale: float = 0.02):
        super().__init__()
        self.M = nn.Parameter(torch.randn(projection_dim, projection_dim) * init_scale)

    def forward(self, v_A: torch.Tensor, v_B: torch.Tensor) -> torch.Tensor:
        W = self.M - self.M.t()
        W_v_B = torch.matmul(v_B, W.t())
        return torch.sum(v_A * W_v_B, dim=1, keepdim=True)


class SkillDifference(nn.Module):
    """
    Odd-function skill module mapping trophy difference to a logit adjustment:
    f(x) = (h(x) - h(-x)) / 2, guaranteeing f(-x) = -f(x) and f(0) = 0.
    """

    def __init__(self, hidden_dim: int = 8, scaling_factor: float = 0.001):
        super().__init__()
        self.scaling_factor = scaling_factor
        self.mlp = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self._init_weights()

    def _init_weights(self):
        for module in self.mlp.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, trophy_diff: torch.Tensor) -> torch.Tensor:
        td = trophy_diff.unsqueeze(1) if trophy_diff.dim() == 1 else trophy_diff
        td_scaled = td * self.scaling_factor
        return 0.5 * (self.mlp(td_scaled) - self.mlp(-td_scaled))


class MatchupModel(nn.Module):
    """
    Siamese Matchup Model combining shared DeckEncoder, BradleyTerryHead,
    and SkillDifference logit bias.
    """

    def __init__(self, encoder: DeckEncoder, head: BradleyTerryHead, skill: SkillDifference):
        super().__init__()
        self.encoder = encoder
        self.head = head
        self.skill = skill

    def forward(
        self,
        p1_deck: torch.Tensor,
        p2_deck: torch.Tensor,
        trophy_diff: torch.Tensor,
        p1_evo_mask: torch.Tensor | None = None,
        p2_evo_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        v_A = self.encoder(p1_deck, p1_evo_mask)
        v_B = self.encoder(p2_deck, p2_evo_mask)
        return self.head(v_A, v_B) + self.skill(trophy_diff)

    def predict_proba(
        self,
        p1_deck: torch.Tensor,
        p2_deck: torch.Tensor,
        trophy_diff: torch.Tensor,
        p1_evo_mask: torch.Tensor | None = None,
        p2_evo_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return torch.sigmoid(self.forward(p1_deck, p2_deck, trophy_diff, p1_evo_mask, p2_evo_mask))

    def predict_intrinsic(
        self,
        p1_deck: torch.Tensor,
        p2_deck: torch.Tensor,
        p1_evo_mask: torch.Tensor | None = None,
        p2_evo_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        v_A = self.encoder(p1_deck, p1_evo_mask)
        v_B = self.encoder(p2_deck, p2_evo_mask)
        return torch.sigmoid(self.head(v_A, v_B))


class CrossDeckInteractionNet(nn.Module):
    """
    Antisymmetric Cross-Deck Interaction Network (DL-3).
    Combines [v_A, v_B, |v_A - v_B|, v_A * v_B] in pair_mlp and computes:
        theta = 0.5 * (pair_mlp(feat_ab) - pair_mlp(feat_ba)) + skill(trophy_diff)
    guaranteeing P(A, A) = 0.50 and P(A, B) + P(B, A) = 1.0 by construction.
    """

    def __init__(
        self,
        encoder: DeckEncoder,
        skill: SkillDifference,
        projection_dim: int = 16,
        pair_hidden_dim: int = 32,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.encoder = encoder
        self.skill = skill
        self.pair_mlp = nn.Sequential(
            nn.Linear(projection_dim * 4, pair_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(pair_hidden_dim, 1),
        )
        for module in self.pair_mlp.modules():
            if isinstance(module, nn.Linear):
                init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    init.zeros_(module.bias)

    def forward(
        self,
        p1_deck: torch.Tensor,
        p2_deck: torch.Tensor,
        trophy_diff: torch.Tensor,
        p1_evo_mask: torch.Tensor | None = None,
        p2_evo_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        v_A = self.encoder(p1_deck, p1_evo_mask)
        v_B = self.encoder(p2_deck, p2_evo_mask)
        feat_ab = torch.cat([v_A, v_B, torch.abs(v_A - v_B), v_A * v_B], dim=1)
        feat_ba = torch.cat([v_B, v_A, torch.abs(v_B - v_A), v_B * v_A], dim=1)
        theta = 0.5 * (self.pair_mlp(feat_ab) - self.pair_mlp(feat_ba))
        return theta + self.skill(trophy_diff)

    def predict_proba(
        self,
        p1_deck: torch.Tensor,
        p2_deck: torch.Tensor,
        trophy_diff: torch.Tensor,
        p1_evo_mask: torch.Tensor | None = None,
        p2_evo_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return torch.sigmoid(self.forward(p1_deck, p2_deck, trophy_diff, p1_evo_mask, p2_evo_mask))

    def predict_intrinsic(
        self,
        p1_deck: torch.Tensor,
        p2_deck: torch.Tensor,
        p1_evo_mask: torch.Tensor | None = None,
        p2_evo_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        td_zero = torch.zeros((p1_deck.size(0), 1), dtype=torch.float32, device=p1_deck.device)
        return torch.sigmoid(self.forward(p1_deck, p2_deck, td_zero, p1_evo_mask, p2_evo_mask))
