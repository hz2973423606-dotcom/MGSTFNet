import torch
from torch import nn


CHANNELS = ("Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
            "F7", "F8", "T7", "T8", "P7", "P8", "Fz", "Cz", "Pz")

LOCAL_EDGES = (
    ("Fp1", "Fp2"), ("Fp1", "F3"), ("Fp1", "F7"), ("Fp1", "Fz"),
    ("Fp2", "F4"), ("Fp2", "F8"), ("Fp2", "Fz"),
    ("F7", "F3"), ("F3", "Fz"), ("Fz", "F4"), ("F4", "F8"),
    ("F7", "T7"), ("F3", "C3"), ("Fz", "Cz"), ("F4", "C4"), ("F8", "T8"),
    ("T7", "C3"), ("C3", "Cz"), ("Cz", "C4"), ("C4", "T8"),
    ("T7", "P7"), ("C3", "P3"), ("Cz", "Pz"), ("C4", "P4"), ("T8", "P8"),
    ("P7", "P3"), ("P3", "Pz"), ("Pz", "P4"), ("P4", "P8"),
    ("P7", "O1"), ("P3", "O1"), ("Pz", "O1"), ("Pz", "O2"),
    ("P4", "O2"), ("P8", "O2"), ("O1", "O2"),
)


def graph_partitions(connectivity):
    """Return [MS1–MS4, partition, source, target], ordered as self, local, microstate."""
    weights = torch.as_tensor(connectivity, dtype=torch.float32).detach()
    if weights.shape != (4, 19, 19):
        raise ValueError("Expected four 19-by-19 absolute correlation matrices")
    if not torch.isfinite(weights).all() or (weights < 0).any() or (weights > 1).any():
        raise ValueError("Absolute correlations must be finite and in [0, 1]")
    if not torch.allclose(weights, weights.transpose(1, 2), atol=1e-6, rtol=0):
        raise ValueError("Connectivity must be symmetric")

    a_self = torch.eye(19, device=weights.device, dtype=weights.dtype)
    a_local = torch.zeros_like(a_self)
    for left, right in LOCAL_EDGES:
        i, j = CHANNELS.index(left), CHANNELS.index(right)
        a_local[i, j] = a_local[j, i] = 1

    weights = (weights + weights.transpose(1, 2)) * 0.5
    ranked = weights.masked_fill(a_self.bool(), -torch.inf)
    neighbors = ranked.argsort(dim=-1, descending=True, stable=True)[..., :8]
    selected = torch.zeros_like(weights).scatter_(-1, neighbors, weights.gather(-1, neighbors))
    state_graphs = torch.maximum(selected, selected.transpose(1, 2))
    return torch.stack((a_self.expand_as(state_graphs), a_local.expand_as(state_graphs), state_graphs), dim=1)


class GraphConvBlock(nn.Module):
    """Three partition-specific projections followed by temporal convolution."""

    def __init__(self, inputs, outputs, residual):
        super().__init__()
        self.edge_importance = nn.Parameter(torch.ones(3, 19, 19))
        self.projection = nn.Conv2d(inputs, 3 * outputs, 1)
        self.temporal = nn.Sequential(
            nn.BatchNorm2d(outputs), nn.ReLU(),
            nn.Conv2d(outputs, outputs, (5, 1), padding=(2, 0)),
            nn.BatchNorm2d(outputs),
            nn.Dropout(0.0),
        )
        self.residual = (
            nn.Sequential(nn.Conv2d(inputs, outputs, 1), nn.BatchNorm2d(outputs))
            if residual else None
        )

    def forward(self, x, partitions, states):
        adjacency = partitions * self.edge_importance
        inv_sqrt_degree = adjacency.sum(-1).clamp_min(1e-6).rsqrt()
        normalized = inv_sqrt_degree.unsqueeze(-1) * adjacency * inv_sqrt_degree.unsqueeze(-2)
        active = normalized.index_select(0, states.flatten()).reshape(*states.shape, 3, 19, 19)
        features = self.projection(x).unflatten(1, (3, -1))
        propagated = torch.einsum("btrsd,brcts->bctd", active, features)
        y = self.temporal(propagated)
        if self.residual is not None:
            y = y + self.residual(x)
        return y.relu()


class MCGE(nn.Module):
    """Microstate-Conditioned Graph Encoder with self, local and state partitions."""

    def __init__(self, connectivity):
        super().__init__()
        self.register_buffer("partitions", graph_partitions(connectivity))
        self.input_norm = nn.BatchNorm1d(19)
        self.blocks = nn.ModuleList([
            GraphConvBlock(1, 64, False),
            GraphConvBlock(64, 128, True),
            GraphConvBlock(128, 256, True),
        ])
        self.output = nn.Conv2d(256, 128, 1)

    def forward(self, eeg, states):
        if states.shape != eeg.shape[:2]:
            raise ValueError("Each EEG sample needs one state per time point")
        x = self.input_norm(eeg.transpose(1, 2)).transpose(1, 2).unsqueeze(1)
        for block in self.blocks:
            x = block(x, self.partitions, states)
        return self.output(x)
