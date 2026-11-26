import yaml
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from src.data_pipeline.dataset import create_dataloaders
from src.models.baselines import DeepLOB, VanillaTransformer
from src.training.trainer import ModelTrainer


def train_single_baseline(model_name: str, model: nn.Module, train_loader, val_loader, cfg):
    print(f"\n================ Running Benchmark: {model_name} ================")
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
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
        patience=5,
        model_name=f"{model_name.lower()}_best.pt",
    )
    return trainer.evaluate()


def main():
    assert torch.cuda.is_available(), "CRITICAL: CUDA is not available. Training will not proceed on CPU!"
    torch.backends.cudnn.benchmark = True  # Optimizes cuDNN kernel selection for fixed input shapes
    with open("configs/config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    cache_file = Path(cfg["data"]["processed_dir"]) / "fi2010_train_cache.npz"
    cached = np.load(cache_file)

    train_loader, val_loader = create_dataloaders(
        features=cached["features"],
        labels=cached["labels"],
        ofi=cached["ofi"],
        ask_vol_1=cached["ask_vol_1"],
        bid_vol_1=cached["bid_vol_1"],
        window_size=cfg["data"]["window_size"],
        horizon_idx=cfg["data"]["horizon_idx"],
        val_split=cfg["data"]["val_split"],
        batch_size=cfg["data"]["batch_size"],
        num_workers=cfg["data"]["num_workers"],
    )

    # 1. DeepLOB
    deeplob = DeepLOB(num_classes=cfg["data"]["num_classes"])
    res_deeplob = train_single_baseline("DeepLOB", deeplob, train_loader, val_loader, cfg)

    # 2. Vanilla Transformer
    vanilla = VanillaTransformer(
        num_features=cfg["data"]["num_features"],
        d_model=cfg["model"]["d_model"],
        num_heads=cfg["model"]["num_heads"],
        num_layers=cfg["model"]["num_layers"],
        num_classes=cfg["data"]["num_classes"],
        dropout=cfg["model"]["dropout"],
    )
    res_vanilla = train_single_baseline("VanillaTransformer", vanilla, train_loader, val_loader, cfg)

    print("\nBenchmark Evaluation Summary:")
    print(f"DeepLOB            -> Macro-F1: {res_deeplob['macro_f1']:.4f} | MVR: {res_deeplob['mvr_total_pct']:.2f}%")
    print(f"VanillaTransformer -> Macro-F1: {res_vanilla['macro_f1']:.4f} | MVR: {res_vanilla['mvr_total_pct']:.2f}%")


if __name__ == "__main__":
    main()