import torch
from torch import nn

from .mcge import MCGE
from .mgfr import MGFR
from .mte import MTE


class MGSTFNet(nn.Module):
    """Map an EEG window and its aligned microstate labels to HC and ADHD logits."""

    def __init__(self, frames: int, connectivity: torch.Tensor):
        super().__init__()
        if frames < 1:
            raise ValueError("frames must be positive")
        self.frames = frames
        self.mte = MTE()
        self.mcge = MCGE(connectivity)
        self.mgfr = MGFR()
        self.decode = nn.Sequential(nn.Conv2d(256, 64, 1), nn.BatchNorm2d(64), nn.ReLU())
        self.classifier = nn.Linear(64 * frames * 19, 2)

    def forward(self, eeg, states):
        if eeg.ndim != 3 or eeg.shape[1:] != (self.frames, 19):
            raise ValueError(f"Expected EEG shape [B,{self.frames},19]")
        if states.shape != eeg.shape[:2] or states.dtype != torch.long:
            raise ValueError("Expected int64 microstate labels with shape [B,T]")
        if states.device != eeg.device or ((states < 0) | (states > 3)).any():
            raise ValueError("Use state IDs 0–3 on the same device as the EEG")
        temporal = self.mte(eeg)
        spatial = self.mcge(eeg, states)
        fused = self.mgfr(temporal, spatial, states)
        return self.classifier(self.decode(fused).flatten(1))
