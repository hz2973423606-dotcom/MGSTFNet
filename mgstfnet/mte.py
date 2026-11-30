import torch
from torch import nn
from torch.nn import functional as F


def temporal_conv(inputs, outputs, width):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, (width, 1), padding=(width // 2, 0), bias=False),
        nn.BatchNorm2d(outputs),
        nn.ReLU(),
    )


class MTE(nn.Module):
    """Multi-scale Temporal Encoder. Maps [B,T,19] to [B,128,T,19]."""

    def __init__(self):
        super().__init__()
        self.input_norm = nn.BatchNorm1d(19)
        self.stem = temporal_conv(1, 16, 3)
        self.short_branches = nn.ModuleList(temporal_conv(16, 32, k) for k in (3, 5, 7))
        self.lstm_input = temporal_conv(1, 1, 1)
        self.bilstm = nn.LSTM(19, 64, batch_first=True, bidirectional=True)
        self.lstm_norm = nn.BatchNorm1d(128)
        self.long_projection = nn.Linear(128, 32 * 19)
        self.residual = nn.Sequential(nn.Conv2d(1, 128, 1, bias=False), nn.BatchNorm2d(128))

    def forward(self, eeg):
        batch, time, nodes = eeg.shape
        x = self.input_norm(eeg.transpose(1, 2)).transpose(1, 2).unsqueeze(1)
        stem = self.stem(x)
        short = [branch(stem) for branch in self.short_branches]

        sequence, _ = self.bilstm(self.lstm_input(x).squeeze(1))
        sequence = F.relu(self.lstm_norm(sequence.transpose(1, 2))).transpose(1, 2)
        long = F.relu(self.long_projection(sequence)).reshape(batch, time, 32, nodes)
        features = torch.cat([*short, long.transpose(1, 2)], dim=1)
        return F.mish(features + self.residual(x))
