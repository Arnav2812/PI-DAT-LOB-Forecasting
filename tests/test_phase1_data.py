import pytest
import torch
import numpy as np
from src.data_pipeline.preprocessing import (
    calculate_ofi,
    generate_synthetic_fi2010,
)
from src.data_pipeline.dataset import LOBDataset, create_dataloaders


def test_ofi_analytical_correctness():
    """Validates the OFI vectorized implementation against Cont et al. (2014) logic."""
    # Step 0 to Step 1: Bid price up -> OFI += Bid Vol_curr
    p_bid = np.array([100.0, 100.05, 100.05, 100.00], dtype=np.float32)
    v_bid = np.array([10.0, 15.0, 20.0, 20.0], dtype=np.float32)
    p_ask = np.array([100.10, 100.10, 100.15, 100.15], dtype=np.float32)
    v_ask = np.array([12.0, 12.0, 14.0, 10.0], dtype=np.float32)

    ofi = calculate_ofi(p_bid, v_bid, p_ask, v_ask)

    # Step 0: OFI = 0
    assert ofi[0] == 0.0

    # Step 1: p_bid increased (100.0 -> 100.05) -> dV_bid = +15.0
    #         p_ask unchanged (100.10 == 100.10), v_ask unchanged (12.0 == 12.0) -> dV_ask = 0.0
    # Expected: +15.0 - 0.0 = +15.0
    assert ofi[1] == 15.0

    # Step 2: p_bid equal (100.05 == 100.05) -> dV_bid = 20 - 15 = +5.0
    #         p_ask increased (100.10 -> 100.15) -> dV_ask = -v_ask_prev = -12.0
    # Expected: +5.0 - (-12.0) = +17.0
    assert ofi[2] == 17.0


def test_window_causality_and_shapes():
    """Verifies that sliding windows never read forward in time and output exact tensor dimensions."""
    num_ticks = 300
    window_size = 100
    synth = generate_synthetic_fi2010(num_ticks=num_ticks).T

    features = synth[:, :40]
    labels = synth[:, 144:149]
    ofi = calculate_ofi(features[:, 2], features[:, 3], features[:, 0], features[:, 1])

    ds = LOBDataset(
        features=features,
        labels=labels,
        ofi=ofi,
        ask_vol_1=features[:, 1],
        bid_vol_1=features[:, 3],
        window_size=window_size,
        horizon_idx=0,
    )

    assert len(ds) == num_ticks - window_size + 1

    sample = ds[0]
    assert sample["x"].shape == (window_size, 40)
    assert sample["x"].dtype == torch.float32
    assert sample["y"].dtype == torch.int64
    assert sample["y"].item() in [0, 1, 2]

    # Verify boundary causality: sample 0 ends exactly at index 99
    np.testing.assert_allclose(sample["x"][-1].numpy(), features[99])
    assert sample["ofi"].item() == pytest.approx(ofi[99], rel=1e-5)


def test_dataloader_batch_generation():
    """Ensures batches pass cleanly through PyTorch DataLoader with correct batch shapes."""
    num_ticks = 500
    synth = generate_synthetic_fi2010(num_ticks=num_ticks).T
    features = synth[:, :40]
    labels = synth[:, 144:149]
    ofi = calculate_ofi(features[:, 2], features[:, 3], features[:, 0], features[:, 1])

    train_loader, val_loader = create_dataloaders(
        features=features,
        labels=labels,
        ofi=ofi,
        ask_vol_1=features[:, 1],
        bid_vol_1=features[:, 3],
        window_size=100,
        horizon_idx=0,
        val_split=0.2,
        batch_size=32,
        num_workers=0,
    )

    batch = next(iter(train_loader))
    assert batch["x"].shape == (32, 100, 40)
    assert batch["y"].shape == (32,)
    assert batch["ofi"].shape == (32,)
    assert batch["ask_vol_1"].shape == (32,)
    assert batch["bid_vol_1"].shape == (32,)