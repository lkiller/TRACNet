# TRACNet core model

`TRACNet.py` contains the core network implementation for *Target-Referenced Asymmetric Context Learning for Hyperspectral Image Classification*. It is a standalone PyTorch model file and does **not** include training, dataset loading, evaluation, or experiment scripts.

```python
import torch
from TRACNet import TRACNet

model = TRACNet(in_channels=103, num_classes=9, dim=128, depth=2, dropout=0.1)
model.eval()
with torch.no_grad():
    logits = model(torch.randn(1, 103, 15, 15))  # [1, 9]
```

Input is a channel-first hyperspectral patch `[batch, bands, height, width]` with odd spatial dimensions; output is unnormalized class logits. The only Python package dependency is PyTorch. The selective state-space recurrence is implemented with ordinary PyTorch operations and does not require `mamba-ssm` or a custom CUDA kernel.
