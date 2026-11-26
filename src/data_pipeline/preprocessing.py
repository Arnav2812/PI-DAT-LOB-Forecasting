import os
import numpy as np
import yaml
from pathlib import Path


def calculate_ofi(
    prices_bid: np.ndarray,
    volumes_bid: np.ndarray,
    prices_ask: np.ndarray,
    volumes_ask: np.ndarray,
) -> np.ndarray:
    """Computes instantaneous Order Flow Imbalance (OFI) based on Cont et al. (2014).

    Parameters:
    -----------
    prices_bid  : (N,) Best bid prices
    volumes_bid : (N,) Best bid sizes
    prices_ask  : (N,) Best ask prices
    volumes_ask : (N,) Best ask sizes

    Returns:
    --------
    ofi : (N,) Vector of instantaneous order flow imbalance values.
    """
    N = len(prices_bid)
    ofi = np.zeros(N, dtype=np.float32)

    delta_v_bid = np.zeros(N, dtype=np.float32)
    delta_v_ask = np.zeros(N, dtype=np.float32)

    # Bid side dynamics
    p_bid_curr = prices_bid[1:]
    p_bid_prev = prices_bid[:-1]
    v_bid_curr = volumes_bid[1:]
    v_bid_prev = volumes_bid[:-1]

    mask_bid_higher = p_bid_curr > p_bid_prev
    mask_bid_equal = p_bid_curr == p_bid_prev
    mask_bid_lower = p_bid_curr < p_bid_prev

    delta_v_bid[1:][mask_bid_higher] = v_bid_curr[mask_bid_higher]
    delta_v_bid[1:][mask_bid_equal] = (
        v_bid_curr[mask_bid_equal] - v_bid_prev[mask_bid_equal]
    )
    delta_v_bid[1:][mask_bid_lower] = -v_bid_prev[mask_bid_lower]

    # Ask side dynamics
    p_ask_curr = prices_ask[1:]
    p_ask_prev = prices_ask[:-1]
    v_ask_curr = volumes_ask[1:]
    v_ask_prev = volumes_ask[:-1]

    mask_ask_lower = p_ask_curr < p_ask_prev
    mask_ask_equal = p_ask_curr == p_ask_prev
    mask_ask_higher = p_ask_curr > p_ask_prev

    delta_v_ask[1:][mask_ask_lower] = v_ask_curr[mask_ask_lower]
    delta_v_ask[1:][mask_ask_equal] = (
        v_ask_curr[mask_ask_equal] - v_ask_prev[mask_ask_equal]
    )
    delta_v_ask[1:][mask_ask_higher] = -v_ask_prev[mask_ask_higher]

    ofi = delta_v_bid - delta_v_ask
    return ofi


def generate_synthetic_fi2010(num_ticks: int = 1500) -> np.ndarray:
    """Generates realistic synthetic FI-2010 formatted data (149, num_ticks).

    Used for unit testing and offline development before downloading the raw dataset.
    """
    rng = np.random.default_rng(seed=42)
    raw = np.zeros((149, num_ticks), dtype=np.float32)

    base_mid = 100.0 + np.cumsum(rng.normal(0, 0.02, size=num_ticks))

    # Features: 10 levels of Ask P, Ask V, Bid P, Bid V
    for level in range(10):
        spread_step = (level + 1) * 0.05
        # Ask price & vol
        raw[4 * level, :] = base_mid + spread_step
        raw[4 * level + 1, :] = np.abs(rng.normal(20, 5, size=num_ticks)) + 1.0
        # Bid price & vol
        raw[4 * level + 2, :] = base_mid - spread_step
        raw[4 * level + 3, :] = np.abs(rng.normal(20, 5, size=num_ticks)) + 1.0

    # Labels at rows 144..148: labels 1 (Up), 2 (Stationary), 3 (Down)
    for h_idx in range(5):
        raw[144 + h_idx, :] = rng.choice([1.0, 2.0, 3.0], size=num_ticks, p=[0.35, 0.30, 0.35])

    return raw


def parse_and_process_fi2010(file_path: str):
    """Loads a raw FI-2010 text file of shape (149, N), transposes to (N, 149),

    and extracts features, mapped labels (0=Down, 1=Stationary, 2=Up), and OFI.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"FI-2010 file not found at: {file_path}")

    data = np.loadtxt(path)  # Shape: (149, N)
    data = data.T  # Shape: (N, 149)

    features = data[:, :40].astype(np.float32)

    # Map labels: Raw is 1=Up, 2=Stationary, 3=Down
    # Mapped target: 0=Down, 1=Stationary, 2=Up
    raw_labels = data[:, 144:149].astype(np.int64)
    mapped_labels = np.zeros_like(raw_labels)
    mapped_labels[raw_labels == 3] = 0
    mapped_labels[raw_labels == 2] = 1
    mapped_labels[raw_labels == 1] = 2

    # Extract Level 1 quotes:
    # 0: Ask P, 1: Ask V, 2: Bid P, 3: Bid V
    p_ask_1 = features[:, 0]
    v_ask_1 = features[:, 1]
    p_bid_1 = features[:, 2]
    v_bid_1 = features[:, 3]

    ofi = calculate_ofi(p_bid_1, v_bid_1, p_ask_1, v_ask_1)

    return {
        "features": features,
        "labels": mapped_labels,
        "ofi": ofi,
        "ask_vol_1": v_ask_1,
        "bid_vol_1": v_bid_1,
    }


def cache_processed_tensors(config_path: str = "configs/config.yaml"):
    """Reads raw FI-2010 files and caches them as compressed .npz archives."""
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    raw_dir = Path(cfg["data"]["raw_dir"])
    proc_dir = Path(cfg["data"]["processed_dir"])
    proc_dir.mkdir(parents=True, exist_ok=True)

    train_file = raw_dir / cfg["data"]["train_file"]
    if train_file.exists():
        print(f"Processing real training file: {train_file.name}...")
        parsed_train = parse_and_process_fi2010(str(train_file))
    else:
        print(f"Warning: {train_file.name} not found. Generating synthetic fallback data...")
        synth = generate_synthetic_fi2010(num_ticks=15000).T
        features = synth[:, :40].astype(np.float32)
        raw_labels = synth[:, 144:149].astype(np.int64)
        mapped_labels = np.zeros_like(raw_labels)
        mapped_labels[raw_labels == 3] = 0
        mapped_labels[raw_labels == 2] = 1
        mapped_labels[raw_labels == 1] = 2
        ofi = calculate_ofi(features[:, 2], features[:, 3], features[:, 0], features[:, 1])
        parsed_train = {
            "features": features,
            "labels": mapped_labels,
            "ofi": ofi,
            "ask_vol_1": features[:, 1],
            "bid_vol_1": features[:, 3],
        }

    save_path = proc_dir / "fi2010_train_cache.npz"
    np.savez_compressed(save_path, **parsed_train)
    print(f"Cached processed dataset to: {save_path}")