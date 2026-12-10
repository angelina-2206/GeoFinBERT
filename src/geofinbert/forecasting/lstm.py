"""
Neural Sequence Forecasting Architectures:
  - MultivariateGPRLSTM (Draft.pdf Eq. 4-7)
  - TimeSeriesTransformer (Draft.pdf Table 3 self-attention sequence benchmark)
"""

import torch
import torch.nn as nn
from geofinbert.forecasting.lstm_model import MultivariateGPRLSTM


class TimeSeriesTransformer(nn.Module):
    """Lightweight encoder-only Transformer benchmark for monthly commodity sequences."""

    def __init__(
        self,
        input_dim: int,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.2,
        ensure_positive: bool = False,
    ):
        super().__init__()
        self.ensure_positive = ensure_positive
        self.proj = nn.Linear(input_dim, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)
        self.softplus = nn.Softplus()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        h = self.encoder(h)
        last = self.norm(h[:, -1, :])
        pred = self.head(last).squeeze(-1)
        if self.ensure_positive:
            pred = self.softplus(pred) + 1e-6
        return pred


__all__ = ["MultivariateGPRLSTM", "TimeSeriesTransformer"]
