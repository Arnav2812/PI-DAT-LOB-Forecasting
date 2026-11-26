import yaml
from pathlib import Path
import numpy as np
import torch
import torch.optim as optim

from src.data_pipeline.preprocessing import cache_processed_tensors
from src.data_pipeline.dataset import create_dataloaders
from src.models.pi_dat import PIDAT
from src.physics_loss.ofi_loss import CompositeOFIPenaltyLoss
from src.training.trainer import ModelTrainer


def main():
    assert torch.cuda.is_available(), "CRITICAL: CUDA is not available. Training will not proceed on CPU!"
    torch.backends.cudnn.benchmark = True  # Optimizes cuDNN kernel selection for fixed input shapes
    config_path = "configs/config.yaml"
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    cache_file = Path(cfg["data"]["processed_dir"]) / "fi2010_train_cache.npz"
    if not cache_file.exists():
        print("Cache not found. Generating processed tensors from raw data...")
        cache_processed_tensors(config_path)

    print(f"Loading cached dataset from {cache_file}...")
    cached = np.load(cache_file)
    features = cached["features"]
    labels = cached["labels"]
    ofi = cached["ofi"]
    ask_vol = cached["ask_vol_1"]
    bid_vol = cached["bid_vol_1"]

    train_loader, val_loader = create_dataloaders(
        features=features,
        labels=labels,
        ofi=ofi,
        ask_vol_1=ask_vol,
        bid_vol_1=bid_vol,
        window_size=cfg["data"]["window_size"],
        horizon_idx=cfg["data"]["horizon_idx"],
        val_split=cfg["data"]["val_split"],
        batch_size=cfg["data"]["batch_size"],
        num_workers=cfg["data"]["num_workers"],
    )

    # Initialize PI-DAT model
    model = PIDAT(
        num_features=cfg["data"]["num_features"],
        seq_len=cfg["data"]["window_size"],
        d_spatial=32,
        d_model=cfg["model"]["d_model"],
        num_heads=cfg["model"]["num_heads"],
        gamma=cfg["model"]["spatial_decay_gamma"],
        num_classes=cfg["data"]["num_classes"],
        dropout=cfg["model"]["dropout"],
    )

    criterion = CompositeOFIPenaltyLoss(
        lambda_phys=cfg["physics"]["lambda_phys"], label_smoothing=0.05
    )

    optimizer = optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["lr"],
        weight_decay=cfg["training"]["weight_decay"],
    )

    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["training"]["epochs"], eta_min=1e-6
    )

    trainer = ModelTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=cfg["training"]["device"],
        mixed_precision=cfg["training"]["mixed_precision"],
    )

    history = trainer.fit(
        epochs=cfg["training"]["epochs"],
        patience=7,
        model_name="pi_dat_best.pt",
    )
    print("PI-DAT training complete.")


if __name__ == "__main__":
    main()