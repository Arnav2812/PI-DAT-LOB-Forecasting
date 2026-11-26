import torch
import torch.nn as nn
import math


class DeepLOB(nn.Module):
    """DeepLOB Benchmark Architecture (Zhang, Zohren, & Roberts, IEEE TSP 2019).

    Combines 2D convolutions over the LOB depth with an Inception block
    and an LSTM temporal encoder.
    Input shape: (B, T=100, D=40)
    Output shape: (B, num_classes=3)
    """

    def __init__(self, num_classes: int = 3):
        super().__init__()

        # Conv Block 1: 40 features -> 20 (groups adjacent price & volume)
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=(1, 2), stride=(1, 2)),
            nn.LeakyReLU(negative_slope=0.01),
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=(4, 1), padding="same"),
            nn.LeakyReLU(negative_slope=0.01),
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=(4, 1), padding="same"),
            nn.LeakyReLU(negative_slope=0.01),
        )

        # Conv Block 2: 20 -> 10 features
        self.conv2 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=(1, 2), stride=(1, 2)),
            nn.LeakyReLU(negative_slope=0.01),
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=(4, 1), padding="same"),
            nn.LeakyReLU(negative_slope=0.01),
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=(4, 1), padding="same"),
            nn.LeakyReLU(negative_slope=0.01),
        )

        # Conv Block 3: Collapses all 10 remaining depth features
        self.conv3 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=(1, 10)),
            nn.LeakyReLU(negative_slope=0.01),
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=(4, 1), padding="same"),
            nn.LeakyReLU(negative_slope=0.01),
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=(4, 1), padding="same"),
            nn.LeakyReLU(negative_slope=0.01),
        )

        # Inception Module across temporal tick sequences
        self.inp1 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=(1, 1), padding="same"),
            nn.LeakyReLU(negative_slope=0.01),
        )
        self.inp2 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=(3, 1), padding="same"),
            nn.LeakyReLU(negative_slope=0.01),
        )
        self.inp3 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=(5, 1), padding="same"),
            nn.LeakyReLU(negative_slope=0.01),
        )

        # LSTM Temporal Layer: 64*3 = 192 features
        self.lstm = nn.LSTM(input_size=192, hidden_size=64, num_layers=1, batch_first=True)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (B, T=100, D=40) -> expand channel dim: (B, 1, 100, 40)
        x = x.unsqueeze(1)

        x = self.conv1(x)  # (B, 32, 100, 20)
        x = self.conv2(x)  # (B, 32, 100, 10)
        x = self.conv3(x)  # (B, 32, 100, 1)

        x1 = self.inp1(x)  # (B, 64, 100, 1)
        x2 = self.inp2(x)  # (B, 64, 100, 1)
        x3 = self.inp3(x)  # (B, 64, 100, 1)
        x = torch.cat((x1, x2, x3), dim=1)  # (B, 192, 100, 1)

        x = x.squeeze(3).permute(0, 2, 1)  # (B, 100, 192)
        lstm_out, _ = self.lstm(x)         # (B, 100, 64)
        logits = self.fc(lstm_out[:, -1, :])  # Predict on final tick
        return logits


class VanillaTransformer(nn.Module):
    """Vanilla Unconstrained Transformer Baseline (Wallbridge 2020 / Ding et al. 2021).

    Processes the sequence of 40-dimensional order book snapshots using unconstrained
    self-attention without microstructural physical priors.
    """

    def __init__(
        self,
        num_features: int = 40,
        d_model: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        num_classes: int = 3,
        dropout: float = 0.1,
        max_len: int = 100,
    ):
        super().__init__()
        self.input_proj = nn.Linear(num_features, d_model)
        self.pos_embedding = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        self.dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T=100, D=40)
        b, t, _ = x.shape
        h = self.input_proj(x) + self.pos_embedding[:, :t, :]
        h = self.dropout(h)
        h = self.transformer(h)
        logits = self.head(h[:, -1, :])  # Predict from last tick representation
        return logits