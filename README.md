# MGSTFNet

PyTorch implementation of the Microstate-Guided Spatio-Temporal Fusion Network for 19-channel EEG. The model takes an EEG window, its aligned microstate labels, and the four connectivity matrices for the corresponding fold.

| Module | Operation | Output |
| --- | --- | --- |
| [MTE](mgstfnet/mte.py) | Parallel temporal convolutions and a bidirectional LSTM | `[B,128,T,19]` |
| [MCGE](mgstfnet/mcge.py) | Graph convolution over self, local and microstate partitions | `[B,128,T,19]` |
| [MGFR](mgstfnet/mgfr.py) | Temporal and spatial MGIBs, followed by cross-attention and self-attention along time | `[B,256,T,19]` |
| [MGSTFNet](mgstfnet/model.py) | Combines both encoders, the fusion refiner and the classification head | `[B,2]` logits in HC, ADHD order |

## Forward pass

Run the example from the repository root with Python and PyTorch 2.x. The example uses synthetic inputs and random model weights.

```python
import torch
from mgstfnet import MGSTFNet

frames = 200
connectivity = torch.stack([torch.corrcoef(torch.randn(19, 128)).abs() for _ in range(4)])
model = MGSTFNet(frames, connectivity).eval()
eeg = torch.randn(1, frames, 19)
states = torch.randint(0, 4, (1, frames))

with torch.inference_mode():
    logits = model(eeg, states)
print(logits.shape)
```

For study inputs, supply float32 EEG and int64 labels (MS1–MS4 encoded as 0–3) aligned to the same time points after three-point smoothing. The pediatric input spans 5 s at 128 Hz. The adult input spans 0.8 s at 250 Hz. Use the same channel order for the EEG and both axes of every connectivity matrix:

```text
Fp1 Fp2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T7 T8 P7 P8 Fz Cz Pz
```

Preprocessing methods, artifact-handling parameters and input conventions are documented in [docs/preprocessing.md](docs/preprocessing.md), with citations in [docs/references.bib](docs/references.bib). Pediatric ASR uses reconstruction; adult ASR uses time-segment rejection.

The four input matrices contain absolute channel correlations estimated for MS1–MS4 from the training fold. MCGE uses the partition order shown in Fig. 1.

| Partition | Code | Edges |
| --- | --- | --- |
| Self | `a_self` | Identity matrix |
| Local | `a_local` | 36 undirected electrode-neighborhood edges, zero diagonal |
| Microstate | `state_graphs` | Current state's weighted graph, zero diagonal. Each node selects its eight strongest off-diagonal correlations. An edge is retained if either endpoint selects it. |

Each block learns a separate edge-importance matrix for each partition. The code indexes edges as `[source, target]`, computes degrees by summing over targets, and accumulates projected source features at each target. In the manuscript's node-by-feature notation, the left multiplier is the transpose of this normalized source-by-target array. The archived experiment implementation included self-loops in the local and microstate partitions.

In Fig. 2, `temporal_mgib` and `spatial_mgib` share the initial fused query and its scalar gate. Each has a separate key gate, Q/K/V projections, interaction-feature path and context-conditioned update. The gates modulate Q and K. V carries the projected branch feature. In the implementation of Ψ, a learned output projection follows the element-wise product and precedes the final ReLU. The updated fusion supplies the common query for the two second-stage cross-attention blocks in Fig. 1.
