import yaml
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from src.data_pipeline.dataset import create_dataloaders
from src.models.baselines import VanillaTransformer
from src.models.pi_dat import PIDAT
from src.physics_loss.ofi_loss import CompositeOFIPenaltyLoss
from src.training.trainer import ModelTrainer
from src.evaluation.visualizer import export_latex_ablation_table, plot_training_curves


def run_ablation_study():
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

    ablation_results = []

    # Config 1: Vanilla Transformer (No Mask, Standard CE)
    m1 = VanillaTransformer(
        num_features=40, d_model=cfg["model"]["d_model"], num_heads=cfg["model"]["num_heads"],
        num_layers=cfg["model"]["num_layers"], num_classes=3, dropout=cfg["model"]["dropout"]
    )
    t1 = ModelTrainer(
        model=m1, train_loader=train_loader, val_loader=val_loader,
        criterion=nn.CrossEntropyLoss(label_smoothing=0.05),
        optimizer=optim.AdamW(m1.parameters(), lr=cfg["training"]["lr"], weight_decay=1e-4),
        device=cfg["training"]["device"], mixed_precision=cfg["training"]["mixed_precision"]
    )
    t1.fit(epochs=cfg["training"]["epochs"], patience=4, model_name="ablation_vanilla.pt")
    res1 = t1.evaluate()
    res1["model_name"] = "Vanilla Transformer"
    ablation_results.append(res1)

    # Config 2: Proposed PI-DAT Mask Only (Gamma=0.1, Lambda_phys=0.0)
    m2 = PIDAT(
        num_features=40, seq_len=100, d_spatial=32, d_model=cfg["model"]["d_model"],
        num_heads=cfg["model"]["num_heads"], gamma=0.1, num_classes=3, dropout=cfg["model"]["dropout"]
    )
    t2 = ModelTrainer(
        model=m2, train_loader=train_loader, val_loader=val_loader,
        criterion=CompositeOFIPenaltyLoss(lambda_phys=0.0, label_smoothing=0.05),
        optimizer=optim.AdamW(m2.parameters(), lr=cfg["training"]["lr"], weight_decay=1e-4),
        device=cfg["training"]["device"], mixed_precision=cfg["training"]["mixed_precision"]
    )
    t2.fit(epochs=cfg["training"]["epochs"], patience=4, model_name="ablation_mask_only.pt")
    res2 = t2.evaluate()
    res2["model_name"] = "PI-DAT (Mask Only)"
    ablation_results.append(res2)

    # Config 3: Full Proposed PI-DAT (Structural Mask + OFI Physics Loss)
    m3 = PIDAT(
        num_features=40, seq_len=100, d_spatial=32, d_model=cfg["model"]["d_model"],
        num_heads=cfg["model"]["num_heads"], gamma=0.1, num_classes=3, dropout=cfg["model"]["dropout"]
    )
    t3 = ModelTrainer(
        model=m3, train_loader=train_loader, val_loader=val_loader,
        criterion=CompositeOFIPenaltyLoss(lambda_phys=cfg["physics"]["lambda_phys"], label_smoothing=0.05),
        optimizer=optim.AdamW(m3.parameters(), lr=cfg["training"]["lr"], weight_decay=1e-4),
        device=cfg["training"]["device"], mixed_precision=cfg["training"]["mixed_precision"]
    )
    history3 = t3.fit(epochs=cfg["training"]["epochs"], patience=5, model_name="pi_dat_full_best.pt")
    res3 = t3.evaluate()
    res3["model_name"] = "\\textbf{PI-DAT (Proposed Full)}"
    ablation_results.append(res3)

    # Export visualizations and LaTeX table
    plot_training_curves(history3, "outputs/figures/training_curves.png")
    export_latex_ablation_table(ablation_results, "outputs/logs/ablation_table.tex")


if __name__ == "__main__":
    run_ablation_study()