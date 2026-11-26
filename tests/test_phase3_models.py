import pytest
import torch
from src.models.baselines import DeepLOB, VanillaTransformer
from src.models.pi_dat import PIDAT


def test_models_forward_and_backward_passes():
    """Smoke test ensuring DeepLOB, Vanilla Transformer, and PI-DAT process batches

    and generate valid non-null backward gradients.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = 8
    seq_len = 100
    num_features = 40
    num_classes = 3

    models = [
        DeepLOB(num_classes=num_classes),
        VanillaTransformer(num_features=num_features, num_classes=num_classes),
        PIDAT(num_features=num_features, seq_len=seq_len, num_classes=num_classes),
    ]

    for model in models:
        model.to(device)
        model.train()

        x = torch.randn(batch_size, seq_len, num_features, device=device, requires_grad=True)
        logits = model(x)

        assert logits.shape == (batch_size, num_classes), f"{model.__class__.__name__} wrong shape"
        assert not torch.isnan(logits).any(), f"{model.__class__.__name__} produced NaNs"

        loss = logits.sum()
        loss.backward()

        assert x.grad is not None
        assert not torch.isnan(x.grad).any()


def test_pidat_causal_temporal_isolation():
    """Strict verification that corrupting future ticks (t > 50) does not leak information

    into earlier tick representations (t <= 50).
    """
    model = PIDAT(num_features=40, seq_len=100, num_classes=3)
    model.eval()

    # Input sequence 1
    x1 = torch.randn(2, 100, 40)

    # Input sequence 2: Identical up to tick 50, corrupted with random noise from tick 51 onward
    x2 = x1.clone()
    x2[:, 51:, :] = torch.randn(2, 49, 40) * 10.0

    with torch.no_grad():
        # Trace through spatial and temporal blocks
        b, t, d = x1.shape
        h1 = model.spatial_pool(model.spatial_block(x1.reshape(b * t, d, 1))[0].view(b * t, -1)).view(b, t, -1)
        h2 = model.spatial_pool(model.spatial_block(x2.reshape(b * t, d, 1))[0].view(b * t, -1)).view(b, t, -1)

        h1 = h1 + model.temp_pos_embed
        h2 = h2 + model.temp_pos_embed

        out1, _ = model.temporal_block(h1)
        out2, _ = model.temporal_block(h2)

    # The representation at tick 50 MUST be bitwise identical
    diff = torch.abs(out1[:, :51, :] - out2[:, :51, :]).max().item()
    assert diff < 1e-5, f"Lookahead bias detected! Max absolute difference at t<=50: {diff}"


def test_pidat_spatial_mask_pruning():
    """Verifies that the spatial attention module prunes illegal deep cross-book links to zero."""
    model = PIDAT(num_features=40, seq_len=100)
    model.eval()

    x = torch.randn(1, 100, 40)
    _, attn_dict = model(x, return_attention=True)

    spatial_attn = attn_dict["spatial_attention"]  # Shape: (B=1, T=100, heads=4, 40, 40)

    # Deep Ask (Level 9 Ask: feature 36) vs Deep Bid (Level 9 Bid: feature 38)
    deep_cross_book_attn = spatial_attn[0, -1, :, 36, 38]

    # Attention weights must be effectively zero (< 1e-6) across all heads
    assert torch.all(deep_cross_book_attn < 1e-6), "Structural penalty mask failed to prune cross-book weights"


def test_parameter_budget_and_vram_footprint():
    """Ensures PI-DAT parameter count is lean (< 500K params) for fast laptop training."""
    model = PIDAT(num_features=40, seq_len=100, d_spatial=32, d_model=64)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"\nTotal Trainable Parameters in PI-DAT: {total_params:,}")
    assert total_params < 500_000, "Model parameter size exceeds lightweight target budget"