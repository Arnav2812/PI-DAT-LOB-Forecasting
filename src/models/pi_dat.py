import torch
import torch.nn as nn
import torch.nn.functional as F
from src.models.attention_masks import (
    build_lob_spatial_penalty_mask,
    build_causal_temporal_mask,
)


class SpatialPhysicsAttention(nn.Module):
    """Multi-Head Spatial Attention with Structural Penalty Mask M.

    Operates across the 40 price/volume levels at each tick timestamp.
    Enforces queue distance decay and zeroes out illegal deep cross-book links.
    """

    def __init__(
        self,
        num_features: int = 40,
        d_spatial: int = 32,
        num_heads: int = 4,
        gamma: float = 0.1,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert d_spatial % num_heads == 0, "d_spatial must be divisible by num_heads"
        self.num_features = num_features
        self.d_spatial = d_spatial
        self.num_heads = num_heads
        self.head_dim = d_spatial // num_heads

        # Scalar feature embedding + level identity embedding
        self.feature_proj = nn.Linear(1, d_spatial)
        self.level_id_embed = nn.Parameter(torch.randn(1, num_features, d_spatial) * 0.02)

        self.q_proj = nn.Linear(d_spatial, d_spatial)
        self.k_proj = nn.Linear(d_spatial, d_spatial)
        self.v_proj = nn.Linear(d_spatial, d_spatial)
        self.out_proj = nn.Linear(d_spatial, d_spatial)

        self.norm = nn.LayerNorm(d_spatial)
        self.dropout = nn.Dropout(dropout)

        # Register structural penalty mask M as a non-trainable persistent buffer
        penalty_mask = build_lob_spatial_penalty_mask(
            num_features=num_features, gamma=gamma, penalty_val=1e4
        )
        self.register_buffer("penalty_mask", penalty_mask)

    def forward(
        self, x: torch.Tensor, return_attention: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # x: (B * T, num_features=40, 1)
        bt, num_f, _ = x.shape

        h = self.feature_proj(x) + self.level_id_embed  # (bt, 40, d_spatial)

        q = self.q_proj(h).view(bt, num_f, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bt, num_f, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bt, num_f, self.num_heads, self.head_dim).transpose(1, 2)

        # Attention scores with structural penalty mask M
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        scores = scores + self.penalty_mask.unsqueeze(0).unsqueeze(0)  # Broadcast over batch & heads

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        context = torch.matmul(attn_weights, v)  # (bt, heads, 40, head_dim)
        context = context.transpose(1, 2).contiguous().view(bt, num_f, self.d_spatial)
        out = self.norm(h + self.out_proj(context))

        return (out, attn_weights) if return_attention else (out, None)


class TemporalCausalAttention(nn.Module):
    """Causal Multi-Head Temporal Attention Block over historical ticks (T=100)."""

    def __init__(
        self,
        d_model: int = 64,
        num_heads: int = 4,
        seq_len: int = 100,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )

        # Register causal mask as buffer
        causal_mask = build_causal_temporal_mask(seq_len=seq_len, penalty_val=1e4)
        self.register_buffer("causal_mask", causal_mask)

    def forward(
        self, x: torch.Tensor, return_attention: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # x: (B, T=100, d_model)
        b, t, _ = x.shape

        q = self.q_proj(x).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        scores = scores + self.causal_mask[:t, :t].unsqueeze(0).unsqueeze(0)

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        context = torch.matmul(attn_weights, v)
        context = context.transpose(1, 2).contiguous().view(b, t, self.d_model)

        x = self.norm1(x + self.out_proj(context))
        out = self.norm2(x + self.ffn(x))

        return (out, attn_weights) if return_attention else (out, None)


class PIDAT(nn.Module):
    """Physics-Informed Dual-Attention Transformer (PI-DAT).

    Decouples LOB modeling into:
      1. Spatial Physics-Informed Attention (M-penalized queue dynamics).
      2. Temporal Causal Attention (lookahead-free inter-tick momentum).
    Complexity: O(T^2 + D^2) instead of unconstrained O((T * D)^2).
    """

    def __init__(
        self,
        num_features: int = 40,
        seq_len: int = 100,
        d_spatial: int = 32,
        d_model: int = 64,
        num_heads: int = 4,
        gamma: float = 0.1,
        num_classes: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.num_features = num_features

        # Stage 1: Spatial Attention
        self.spatial_block = SpatialPhysicsAttention(
            num_features=num_features,
            d_spatial=d_spatial,
            num_heads=num_heads,
            gamma=gamma,
            dropout=dropout,
        )

        # Compress spatial representations (40 * d_spatial) -> d_model
        self.spatial_pool = nn.Sequential(
            nn.Linear(num_features * d_spatial, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )

        # Stage 2: Temporal Positional Embedding & Causal Attention
        self.temp_pos_embed = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        self.temporal_block = TemporalCausalAttention(
            d_model=d_model,
            num_heads=num_heads,
            seq_len=seq_len,
            dropout=dropout,
        )

        # Stage 3: Classification Head
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, num_classes),
        )

    def forward(
        self, x: torch.Tensor, return_attention: bool = False
    ) -> tuple[torch.Tensor, dict | None]:
        # x: (B, T=100, D=40)
        b, t, d = x.shape

        # Step 1: Reshape for parallel spatial attention across all ticks
        # (B * T, 40, 1)
        x_spatial_in = x.reshape(b * t, d, 1)
        spatial_out, spatial_attn = self.spatial_block(
            x_spatial_in, return_attention=return_attention
        )

        # Step 2: Pool spatial features into sequential tick embeddings
        # (B * T, 40 * d_spatial) -> (B, T, d_model)
        spatial_flat = spatial_out.view(b * t, -1)
        h_seq = self.spatial_pool(spatial_flat).view(b, t, -1)

        # Step 3: Temporal causal modeling
        h_seq = h_seq + self.temp_pos_embed[:, :t, :]
        temp_out, temp_attn = self.temporal_block(
            h_seq, return_attention=return_attention
        )

        # Step 4: Final prediction using the state at t=99
        logits = self.classifier(temp_out[:, -1, :])

        if return_attention:
            attn_dict = {
                "spatial_attention": spatial_attn.view(b, t, self.spatial_block.num_heads, d, d),
                "temporal_attention": temp_attn,
            }
            return logits, attn_dict

        return logits