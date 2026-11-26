import torch
import numpy as np


def build_lob_spatial_penalty_mask(
    num_features: int = 40,
    gamma: float = 0.1,
    penalty_val: float = 1e4,
) -> torch.Tensor:
    """Constructs the Structural Penalty Matrix M for the Spatial Attention module.

    In the FI-2010 representation (40 features):
      - 10 Ask levels (Price, Volume) at indices 4*l + 0, 4*l + 1
      - 10 Bid levels (Price, Volume) at indices 4*l + 2, 4*l + 3

    Microstructural Constraints:
      1. Same-Side Distance Decay: Liquidity interactions decay with queue distance:
            M[i, j] = -gamma * |level_i - level_j|
      2. Spread / Top-of-Book Coupling: Level 0 Ask and Level 0 Bid are allowed to interact
         (they define the spread and immediate order flow).
      3. Deep Cross-Book Isolation: Interactions between deep asks (level > 0) and
         deep bids (level > 0) are mechanically impossible under exchange matching rules.
         Their attention score is penalized with -penalty_val (effectively 0 after softmax).

    Note on FP16 stability:
      We use penalty_val = 1e4 (10000.0) instead of float('-inf'). In FP16 mixed precision,
      -1e4 safely avoids NaN gradients while e^(-10000) evaluates to exact zero.
    """
    mask = np.zeros((num_features, num_features), dtype=np.float32)

    for i in range(num_features):
        level_i = i // 4
        is_ask_i = (i % 4) in [0, 1]

        for j in range(num_features):
            level_j = j // 4
            is_ask_j = (j % 4) in [0, 1]

            if is_ask_i == is_ask_j:
                # Same side of the book: spatial queue decay
                distance = abs(level_i - level_j)
                mask[i, j] = -gamma * distance
            else:
                # Cross-book interaction (Ask vs Bid)
                if level_i == 0 and level_j == 0:
                    # Top-of-book (Spread interaction): allowed
                    mask[i, j] = 0.0
                elif min(level_i, level_j) == 0:
                    # Top-of-book interacting with near levels: slight decay penalty
                    distance = abs(level_i - level_j)
                    mask[i, j] = -gamma * 2.0 * distance
                else:
                    # Deep cross-book interaction: physically impossible
                    mask[i, j] = -penalty_val

    return torch.from_numpy(mask).float()


def build_causal_temporal_mask(seq_len: int = 100, penalty_val: float = 1e4) -> torch.Tensor:
    """Builds a lower-triangular causal attention mask to prevent lookahead bias.

    Tokens at time t cannot attend to time t' > t.
    """
    mask = torch.triu(torch.full((seq_len, seq_len), -penalty_val), diagonal=1)
    return mask