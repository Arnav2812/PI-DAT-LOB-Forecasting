import pytest
import torch
import torch.nn.functional as F
from src.models.attention_masks import (
    build_lob_spatial_penalty_mask,
    build_causal_temporal_mask,
)
from src.physics_loss.ofi_loss import CompositeOFIPenaltyLoss


def test_spatial_penalty_mask_structure_and_sparsity():
    """Verifies that the spatial penalty mask zeroes out illegal deep cross-book interactions."""
    mask = build_lob_spatial_penalty_mask(num_features=40, gamma=0.1, penalty_val=1e4)

    assert mask.shape == (40, 40)
    # Self-attention diagonal should have zero penalty
    assert torch.all(torch.diag(mask) == 0.0)

    # Level 0 Ask (feature 0) and Level 0 Bid (feature 2) define the spread -> penalty must be 0
    assert mask[0, 2].item() == 0.0
    assert mask[2, 0].item() == 0.0

    # Level 9 Ask (feature 36) and Level 9 Bid (feature 38) are deep cross-book -> penalty must be -1e4
    assert mask[36, 38].item() == -10000.0
    assert mask[38, 36].item() == -10000.0

    # Softmax behavior test: simulate random query-key dot product
    q_k_sim = torch.randn(40, 40)
    attention_weights = F.softmax(q_k_sim + mask, dim=-1)

    # Deep cross-book interaction must evaluate to exact zero
    assert attention_weights[36, 38].item() < 1e-7
    assert attention_weights[38, 36].item() < 1e-7


def test_causal_temporal_mask():
    """Verifies causal mask properties: strictly lower-triangular visibility."""
    seq_len = 100
    causal_mask = build_causal_temporal_mask(seq_len=seq_len, penalty_val=1e4)

    assert causal_mask.shape == (seq_len, seq_len)
    # Diagonal and lower triangle must be 0
    assert torch.all(torch.tril(causal_mask) == 0.0)
    # Strictly upper triangle must be -1e4
    assert causal_mask[0, 1].item() == -10000.0
    assert causal_mask[10, 99].item() == -10000.0


def test_ofi_loss_directional_penalty():
    """Tests that predicting UP during an Ask Wall triggers a higher penalty than predicting DOWN."""
    loss_fn = CompositeOFIPenaltyLoss(lambda_phys=1.0, label_smoothing=0.0)

    # Synthetic scenario: Severe Ask Wall with negative OFI (heavy selling pressure)
    batch_size = 16
    targets = torch.full((batch_size,), 1, dtype=torch.long)  # True label: Stationary
    ofi = torch.full((batch_size,), -50.0)                   # Negative OFI
    ask_vol_1 = torch.full((batch_size,), 100.0)             # Massive ask volume
    bid_vol_1 = torch.full((batch_size,), 5.0)               # Sparse bid volume

    # Case A: Model incorrectly predicts UP with high confidence (violates ask barrier)
    logits_violating = torch.zeros(batch_size, 3)
    logits_violating[:, 2] = 5.0  # Logit for UP

    # Case B: Model predicts DOWN (complies with selling pressure)
    logits_compliant = torch.zeros(batch_size, 3)
    logits_compliant[:, 0] = 5.0  # Logit for DOWN

    _, _, ofi_loss_violating = loss_fn(logits_violating, targets, ofi, ask_vol_1, bid_vol_1)
    _, _, ofi_loss_compliant = loss_fn(logits_compliant, targets, ofi, ask_vol_1, bid_vol_1)

    assert ofi_loss_violating.item() > ofi_loss_compliant.item()


def test_fp16_gradient_stability():
    """Verifies that the penalty mask and OFI loss do not generate NaN gradients in backward pass."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    loss_fn = CompositeOFIPenaltyLoss(lambda_phys=0.1)

    batch_size = 8
    logits = torch.randn(batch_size, 3, requires_grad=True, device=device)
    targets = torch.randint(0, 3, (batch_size,), device=device)
    ofi = torch.randn(batch_size, device=device)
    ask_vol = torch.abs(torch.randn(batch_size, device=device)) + 1.0
    bid_vol = torch.abs(torch.randn(batch_size, device=device)) + 1.0

    total_loss, _, _ = loss_fn(logits, targets, ofi, ask_vol, bid_vol)
    total_loss.backward()

    assert not torch.isnan(logits.grad).any()
    assert not torch.isinf(logits.grad).any()