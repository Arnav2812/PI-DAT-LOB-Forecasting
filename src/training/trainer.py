import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from src.evaluation.metrics import (
    calculate_classification_metrics,
    calculate_microstructural_violation_rate,
)


class ModelTrainer:
    """End-to-end Trainer supporting PyTorch AMP FP16, learning rate scheduling,

    early stopping, and seamless baseline / physics-loss dispatching.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler._LRScheduler | None = None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        mixed_precision: bool = True,
        checkpoint_dir: str = "outputs/checkpoints",
        clip_grad_norm: float = 1.0,
    ):
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion.to(self.device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.clip_grad_norm = clip_grad_norm
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.device_type = "cuda" if self.device.type == "cuda" else "cpu"
        self.use_amp = mixed_precision and (self.device_type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        # Check if criterion is physics-informed (CompositeOFIPenaltyLoss)
        self.is_physics_loss = hasattr(criterion, "lambda_phys")

    def _forward_step(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = batch["x"].to(self.device, non_blocking=True)
        y = batch["y"].to(self.device, non_blocking=True)
        ofi = batch["ofi"].to(self.device, non_blocking=True)
        ask_vol = batch["ask_vol_1"].to(self.device, non_blocking=True)
        bid_vol = batch["bid_vol_1"].to(self.device, non_blocking=True)

        with torch.amp.autocast(device_type=self.device_type, enabled=self.use_amp):
            logits = self.model(x)
            if self.is_physics_loss:
                loss, ce_loss, ofi_loss = self.criterion(logits, y, ofi, ask_vol, bid_vol)
            else:
                loss = self.criterion(logits, y)
                ce_loss = loss
                ofi_loss = torch.tensor(0.0, device=self.device)

        return logits, loss, ofi_loss

    def train_epoch(self) -> dict[str, float]:
        self.model.train()
        total_loss, total_ce, total_ofi = 0.0, 0.0, 0.0
        n_batches = len(self.train_loader)

        for batch in self.train_loader:
            self.optimizer.zero_grad(set_to_none=True)

            logits, loss, ofi_loss = self._forward_step(batch)

            self.scaler.scale(loss).backward()
            if self.clip_grad_norm > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_grad_norm)

            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += loss.item()
            total_ofi += ofi_loss.item()

        if self.scheduler is not None:
            self.scheduler.step()

        return {
            "train_loss": total_loss / max(1, n_batches),
            "train_ofi_loss": total_ofi / max(1, n_batches),
        }

    @torch.no_grad()
    def evaluate(self, loader: DataLoader | None = None) -> dict[str, float]:
        self.model.eval()
        target_loader = loader if loader is not None else self.val_loader

        all_preds = []
        all_targets = []
        all_ofi = []
        all_ask = []
        all_bid = []
        total_loss = 0.0
        
        import time
        start_time = time.time()

        for batch in target_loader:
            x = batch["x"].to(self.device, non_blocking=True)
            y = batch["y"].to(self.device, non_blocking=True)
            ofi = batch["ofi"].to(self.device, non_blocking=True)
            ask_vol = batch["ask_vol_1"].to(self.device, non_blocking=True)
            bid_vol = batch["bid_vol_1"].to(self.device, non_blocking=True)

            with torch.amp.autocast(device_type=self.device_type, enabled=self.use_amp):
                logits = self.model(x)
                if self.is_physics_loss:
                    loss, _, _ = self.criterion(logits, y, ofi, ask_vol, bid_vol)
                else:
                    loss = self.criterion(logits, y)

            total_loss += loss.item()
            preds = torch.argmax(logits, dim=-1)

            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(y.cpu().numpy())
            all_ofi.extend(ofi.cpu().numpy())
            all_ask.extend(ask_vol.cpu().numpy())
            all_bid.extend(bid_vol.cpu().numpy())

        y_true = np.array(all_targets)
        y_pred = np.array(all_preds)
        ofi_arr = np.array(all_ofi)
        ask_arr = np.array(all_ask)
        bid_arr = np.array(all_bid)
        
        end_time = time.time()

        # Calculate milliseconds per batch
        latency_ms_per_batch = ((end_time - start_time) * 1000) / max(1, len(target_loader))
        
        cls_metrics = calculate_classification_metrics(y_true, y_pred)
        mvr_metrics = calculate_microstructural_violation_rate(
            y_pred, ofi_arr, ask_arr, bid_arr
        )

        cls_metrics["val_loss"] = total_loss / max(1, len(target_loader))
        cls_metrics["latency_ms"] = latency_ms_per_batch
        cls_metrics.update(mvr_metrics)
        return cls_metrics

    def fit(
        self,
        epochs: int = 30,
        patience: int = 7,
        model_name: str = "pi_dat_best.pt",
    ) -> list[dict[str, float]]:
        best_f1 = -1.0
        patience_counter = 0
        history = []

        print(f"\n--- Training {self.model.__class__.__name__} on {self.device} (AMP: {self.use_amp}) ---")

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            train_res = self.train_epoch()
            val_res = self.evaluate()
            elapsed = time.time() - t0

            val_f1 = val_res["macro_f1"]
            mvr = val_res["mvr_total_pct"]

            log_entry = {"epoch": epoch, "elapsed_s": elapsed, **train_res, **val_res}
            history.append(log_entry)

            print(
                f"Epoch {epoch:02d}/{epochs:02d} [{elapsed:.1f}s] | "
                f"Train Loss: {train_res['train_loss']:.4f} | "
                f"Val Loss: {val_res['val_loss']:.4f} | "
                f"Val Macro-F1: {val_f1:.4f} | "
                f"MVR: {mvr:.2f}%"
            )

            # Checkpoint on best validation Macro-F1
            if val_f1 > best_f1:
                best_f1 = val_f1
                patience_counter = 0
                save_path = self.checkpoint_dir / model_name
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": self.model.state_dict(),
                        "optimizer_state_dict": self.optimizer.state_dict(),
                        "best_macro_f1": best_f1,
                    },
                    save_path,
                )
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping triggered after {epoch} epochs.")
                    break

        return history