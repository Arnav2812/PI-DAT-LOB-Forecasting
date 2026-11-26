import torch
import torch.nn as nn
import torch.nn.functional as F


class CompositeOFIPenaltyLoss(nn.Module):
    """Composite Loss Function incorporating Cross-Entropy and Order Flow Imbalance (OFI) Physics.

    L_total = L_CE(y, y_hat) + lambda_phys * L_OFI(y_hat, OFI, Q_ask_1, Q_bid_1)

    Label Mapping:
      0 = Down
      1 = Stationary
      2 = Up

    Physics Rules:
      1. Ask Wall Violation: Penalizes predicting UP (class 2) when an Ask Wall exists
         (ask volume dominates bid volume) AND net order flow is selling pressure (OFI < 0).
      2. Bid Wall Violation: Penalizes predicting DOWN (class 0) when a Bid Wall exists
         (bid volume dominates ask volume) AND net order flow is buying pressure (OFI > 0).
    """

    def __init__(self, lambda_phys: float = 0.05, label_smoothing: float = 0.05):
        super().__init__()
        self.lambda_phys = lambda_phys
        self.ce_loss = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        ofi: torch.Tensor,
        ask_vol_1: torch.Tensor,
        bid_vol_1: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Parameters:
        -----------
        logits    : (B, 3) Raw unnormalized model logits
        targets   : (B,) Ground truth class labels (0, 1, 2)
        ofi       : (B,) Instantaneous OFI at prediction timestamp
        ask_vol_1 : (B,) Best ask queue depth
        bid_vol_1 : (B,) Best bid queue depth

        Returns:
        --------
        total_loss   : Differentiable scalar objective
        ce_loss_val  : Standard classification loss scalar
        ofi_loss_val : Microstructural violation penalty scalar
        """
        # Standard classification cross-entropy loss
        ce_loss_val = self.ce_loss(logits, targets)

        if self.lambda_phys <= 0.0:
            return ce_loss_val, ce_loss_val, torch.tensor(0.0, device=logits.device)

        # Probabilities
        probs = F.softmax(logits, dim=-1)
        prob_down = probs[:, 0]
        prob_up = probs[:, 2]

        # Top-of-book total depth for per-sample normalization
        eps = 1e-5
        total_depth = ask_vol_1 + bid_vol_1 + eps

        # Microstructural Queue Imbalance:
        # ask_barrier is near 1.0 when ask volume heavily dominates bid volume (Ask Wall)
        ask_barrier = F.relu((ask_vol_1 - bid_vol_1) / total_depth)
        # bid_barrier is near 1.0 when bid volume heavily dominates ask volume (Bid Wall)
        bid_barrier = F.relu((bid_vol_1 - ask_vol_1) / total_depth)

        # Directional OFI pressure normalized by top-of-book depth
        # OFI < 0 indicates selling pressure; OFI > 0 indicates buying pressure
        ofi_selling_pressure = torch.tanh(F.relu(-ofi) / total_depth)
        ofi_buying_pressure = torch.tanh(F.relu(ofi) / total_depth)

        # Physical Violation Penalties:
        # Predict UP against Ask Wall with active selling pressure
        penalty_up = prob_up * ask_barrier * ofi_selling_pressure

        # Predict DOWN against Bid Wall with active buying pressure
        penalty_down = prob_down * bid_barrier * ofi_buying_pressure

        ofi_loss_val = torch.mean(penalty_up + penalty_down)
        total_loss = ce_loss_val + (self.lambda_phys * ofi_loss_val)

        return total_loss, ce_loss_val, ofi_loss_val