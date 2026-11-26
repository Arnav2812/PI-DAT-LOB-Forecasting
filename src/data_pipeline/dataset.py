import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np


class LOBDataset(Dataset):
    """PyTorch Dataset for Limit Order Book (LOB) sliding windows.

    Returns:
    --------
    x         : (T, 40) Spatial-temporal order book snapshot
    y         : (1,)    Target horizon classification label (0=Down, 1=Stationary, 2=Up)
    ofi       : (1,)    Instantaneous top-of-book OFI at time t
    ask_vol_1 : (1,)    Best ask volume at time t
    bid_vol_1 : (1,)    Best bid volume at time t
    """

    def __init__(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        ofi: np.ndarray,
        ask_vol_1: np.ndarray,
        bid_vol_1: np.ndarray,
        window_size: int = 100,
        horizon_idx: int = 0,
    ):
        assert len(features) == len(labels) == len(ofi), "Mismatched array lengths."
        self.features = torch.from_numpy(features).float()
        # Extract selected horizon column if 2D
        if labels.ndim > 1:
            self.labels = torch.from_numpy(labels[:, horizon_idx]).long()
        else:
            self.labels = torch.from_numpy(labels).long()

        self.ofi = torch.from_numpy(ofi).float()
        self.ask_vol_1 = torch.from_numpy(ask_vol_1).float()
        self.bid_vol_1 = torch.from_numpy(bid_vol_1).float()

        self.window_size = window_size
        self.num_samples = len(self.features) - self.window_size + 1

        if self.num_samples <= 0:
            raise ValueError(
                f"Feature length ({len(self.features)}) must be >= window_size ({self.window_size})"
            )

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int):
        # Sliding historical window [idx : idx + window_size]
        end_idx = idx + self.window_size
        x = self.features[idx:end_idx]  # Shape: (T, 40)

        # Target and queue depth features at the prediction moment (t = end_idx - 1)
        target_idx = end_idx - 1
        y = self.labels[target_idx]
        ofi = self.ofi[target_idx]
        ask_vol = self.ask_vol_1[target_idx]
        bid_vol = self.bid_vol_1[target_idx]

        return {
            "x": x,
            "y": y,
            "ofi": ofi,
            "ask_vol_1": ask_vol,
            "bid_vol_1": bid_vol,
        }


def create_dataloaders(
    features: np.ndarray,
    labels: np.ndarray,
    ofi: np.ndarray,
    ask_vol_1: np.ndarray,
    bid_vol_1: np.ndarray,
    window_size: int = 100,
    horizon_idx: int = 0,
    val_split: float = 0.2,
    batch_size: int = 64,
    num_workers: int = 0,
):
    """Splits historical sequence without lookahead bias and builds PyTorch DataLoaders."""
    total_len = len(features)
    split_point = int(total_len * (1.0 - val_split))

    # Dynamically pin memory only when CUDA GPU is present
    use_pin = torch.cuda.is_available()

    train_ds = LOBDataset(
        features[:split_point], labels[:split_point], ofi[:split_point],
        ask_vol_1[:split_point], bid_vol_1[:split_point], window_size, horizon_idx
    )
    val_ds = LOBDataset(
        features[split_point:], labels[split_point:], ofi[split_point:],
        ask_vol_1[split_point:], bid_vol_1[split_point:], window_size, horizon_idx
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=use_pin
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=use_pin
    )

    return train_loader, val_loader