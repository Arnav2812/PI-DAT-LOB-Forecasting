import pytest
import torch
import numpy as np
from torch.utils.data import DataLoader, TensorDataset

from src.models.pi_dat import PIDAT
from src.physics_loss.ofi_loss import CompositeOFIPenaltyLoss
from src.training.trainer import ModelTrainer
from src.evaluation.metrics import (
    calculate_classification_metrics,
    calculate_microstructural_violation_rate,
)


def test_metrics_and_mvr_calculation():
    """Validates Macro-F1 computation and exact MVR microstructural barrier counts."""
    # Synthetic ground truth & predictions
    y_true = np.array([0, 1, 2, 0, 1, 2])
    y_pred = np.array([0, 1, 2, 2, 1, 0])  # Samples 3 and 5 are misclassifications

    cls_metrics = calculate_classification_metrics(y_true, y_pred)
    assert 0.0 <= cls_metrics["macro_f1"] <= 1.0
    assert 0.0 <= cls_metrics["accuracy"] <= 1.0

    # Queue state setup:
    # Sample 3: Predicts UP (2), Ask Wall present (ask=100, bid=10), OFI negative (-20) -> VIOLATION
    # Sample 5: Predicts DOWN (0), Bid Wall present (ask=10, bid=100), OFI positive (+20) -> VIOLATION
    ofi = np.array([0.0, 0.0, 0.0, -20.0, 0.0, 20.0])
    ask_vol = np.array([10.0, 10.0, 10.0, 100.0, 10.0, 10.0])
    bid_vol = np.array([10.0, 10.0, 10.0, 10.0, 10.0, 100.0])

    mvr = calculate_microstructural_violation_rate(
        y_pred, ofi, ask_vol, bid_vol, wall_ratio_threshold=1.5
    )

    assert mvr["total_violations"] == 2
    assert mvr["mvr_total_pct"] == pytest.approx((2 / 6) * 100.0, rel=1e-3)
    assert mvr["mvr_up_pct"] == pytest.approx((1 / 6) * 100.0, rel=1e-3)
    assert mvr["mvr_down_pct"] == pytest.approx((1 / 6) * 100.0, rel=1e-3)


def test_single_batch_overfit():
    """Sanity check: Model must overfit a single mini-batch (loss drops by > 60%).

    Proves gradient backpropagation, optimizer updates, and loss wiring work correctly.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = 16

    x = torch.randn(batch_size, 100, 40)
    y = torch.randint(0, 3, (batch_size,))
    ofi = torch.randn(batch_size)
    ask_vol = torch.rand(batch_size) * 50.0 + 5.0
    bid_vol = torch.rand(batch_size) * 50.0 + 5.0

    class MockDataset(torch.utils.data.Dataset):
        def __len__(self):
            return batch_size

        def __getitem__(self, idx):
            return {
                "x": x[idx],
                "y": y[idx],
                "ofi": ofi[idx],
                "ask_vol_1": ask_vol[idx],
                "bid_vol_1": bid_vol[idx],
            }

    loader = DataLoader(MockDataset(), batch_size=batch_size, shuffle=False)

    model = PIDAT(num_features=40, seq_len=100, d_spatial=16, d_model=32, num_heads=2)
    criterion = CompositeOFIPenaltyLoss(lambda_phys=0.01)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)

    trainer = ModelTrainer(
        model=model,
        train_loader=loader,
        val_loader=loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        mixed_precision=False,  # CPU / simple testing
    )

    initial_loss = trainer.train_epoch()["train_loss"]
    for _ in range(35):
        final_loss = trainer.train_epoch()["train_loss"]

    # Training loss must drop substantially
    assert final_loss < (initial_loss * 0.40), f"Overfitting failed: {initial_loss:.4f} -> {final_loss:.4f}"


def test_checkpoint_save_and_load(tmp_path):
    """Verifies that model checkpoints serialize and restore identical weights."""
    model = PIDAT(num_features=40, seq_len=100, d_spatial=16, d_model=32, num_heads=2)
    model.eval()

    test_input = torch.randn(2, 100, 40)
    orig_output = model(test_input)

    save_file = tmp_path / "test_model.pt"
    torch.save({"model_state_dict": model.state_dict()}, save_file)

    fresh_model = PIDAT(num_features=40, seq_len=100, d_spatial=16, d_model=32, num_heads=2)
    fresh_model.eval()
    checkpoint = torch.load(save_file)
    fresh_model.load_state_dict(checkpoint["model_state_dict"])

    loaded_output = fresh_model(test_input)
    assert torch.allclose(orig_output, loaded_output, atol=1e-6)