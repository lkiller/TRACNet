"""Core TRACNet network for patch-based hyperspectral classification.

Input:  [N, in_channels, H, W], with odd H and W.
Output: [N, num_classes] unnormalized logits.

This standalone file extracts the relative_dual network used by the project.
It requires PyTorch but no private project modules or custom CUDA kernels.
"""

import torch
from torch import nn
from torch.nn import functional as F


def _group_count(channels, maximum=8):
    """Return the GroupNorm group count used by the original network."""
    for groups in range(min(maximum, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class SelectiveScan1D(nn.Module):
    """The project's plain-PyTorch input-dependent diagonal SSM scan."""

    def __init__(self, width):
        super().__init__()
        self.input_projection = nn.Linear(width, width * 3)
        self.local_mixing = nn.Conv1d(
            width,
            width,
            kernel_size=3,
            padding=1,
            groups=width,
            bias=False,
        )
        initial_rates = torch.linspace(-2.0, 0.0, width)
        self.log_rate = nn.Parameter(initial_rates)
        self.delta_bias = nn.Parameter(torch.full((width,), -0.5))
        self.output_projection = nn.Linear(width, width, bias=False)

    def forward(self, tokens):
        mixed = self.local_mixing(tokens.transpose(1, 2)).transpose(1, 2)
        value, delta, gate = self.input_projection(mixed).chunk(3, dim=-1)

        delta = F.softplus(delta + self.delta_bias)
        rate = F.softplus(self.log_rate).view(1, 1, -1)
        decay = torch.exp(-delta * rate).clamp(min=1e-4, max=0.9999)
        update = (1.0 - decay) * torch.tanh(value)

        state = torch.zeros_like(update[:, 0])
        outputs = []
        for index in range(update.shape[1]):
            state = decay[:, index] * state + update[:, index]
            outputs.append(state)
        sequence = torch.stack(outputs, dim=1)
        sequence = sequence * torch.sigmoid(gate)
        return self.output_projection(sequence)


class BidirectionalSpatialSSMBlock(nn.Module):
    """LayerNorm, forward/reverse scans, and a scaled residual update."""

    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.forward_scan = SelectiveScan1D(dim)
        self.reverse_scan = SelectiveScan1D(dim)
        self.dropout = nn.Dropout(dropout)
        self.residual_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, tokens):
        normalized = self.norm(tokens)
        forward = self.forward_scan(normalized)
        reverse = torch.flip(
            self.reverse_scan(torch.flip(normalized, dims=(1,))), dims=(1,)
        )
        update = 0.5 * (forward + reverse)
        return tokens + self.residual_scale * self.dropout(update)


class CommonGlobalEncoder(nn.Module):
    """Local token embedding followed by bidirectional spatial SSM blocks."""

    def __init__(self, dim, depth=2, dropout=0.1):
        super().__init__()
        if depth < 1:
            raise ValueError("CADDepth must be at least 1")
        self.local_enhancement = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False),
            nn.Conv2d(dim, dim, 1, bias=False),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            [BidirectionalSpatialSSMBlock(dim, dropout=dropout) for _ in range(depth)]
        )
        self.output_norm = nn.LayerNorm(dim)

    def forward(self, features):
        enhanced = self.local_enhancement(features)
        tokens = enhanced.flatten(2).transpose(1, 2)
        for block in self.blocks:
            tokens = block(tokens)
        return self.output_norm(tokens).mean(dim=1)


class DifferenceLocalEncoder(nn.Module):
    """Parallel 3x3/5x5 depthwise branches and pointwise fusion."""

    def __init__(self, dim):
        super().__init__()
        self.branch_3 = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False),
            nn.Conv2d(dim, dim, 1, bias=False),
            nn.GELU(),
        )
        self.branch_5 = nn.Sequential(
            nn.Conv2d(dim, dim, 5, padding=2, groups=dim, bias=False),
            nn.Conv2d(dim, dim, 1, bias=False),
            nn.GELU(),
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(dim * 2, dim, 1, bias=False),
            nn.GroupNorm(_group_count(dim), dim),
            nn.GELU(),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward_map(self, features):
        multi_scale = torch.cat(
            (self.branch_3(features), self.branch_5(features)), dim=1
        )
        return self.fusion(multi_scale)

    def forward(self, features, output_mode="vector"):
        encoded_map = self.forward_map(features)
        if output_mode == "map":
            return encoded_map
        if output_mode == "vector":
            return self.pool(encoded_map).flatten(1)
        raise ValueError("output_mode must be 'vector' or 'map'")


class FeatureClassifier(nn.Module):
    """The original center/global/local feature classifier."""

    def __init__(self, input_dim, hidden_dim, num_classes, dropout=0.1):
        super().__init__()
        self.layers = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, features):
        return self.layers(features)


class TRACNet(nn.Module):
    """Absolute global and target-referenced relative local classifier."""

    def __init__(self, in_channels, num_classes, dim=128, depth=2, dropout=0.1):
        super().__init__()
        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)
        self.dim = int(dim)
        self.depth = int(depth)

        self.shallow_projection = nn.Sequential(
            nn.Conv2d(in_channels, dim, kernel_size=1, bias=False),
            nn.GroupNorm(_group_count(dim), dim),
            nn.GELU(),
        )
        self.global_encoder = CommonGlobalEncoder(
            dim, depth=depth, dropout=dropout
        )
        self.local_encoder = DifferenceLocalEncoder(dim)
        self.register_parameter("beta", None)
        self.classifier = FeatureClassifier(
            3 * dim,
            dim,
            num_classes,
            dropout=dropout,
        )

    def _validate_input(self, x):
        if x.ndim != 4:
            raise ValueError("TRACNet expects [N,C,H,W] input")
        if x.shape[1] != self.in_channels:
            raise ValueError(
                "expected {} input channels, got {}".format(
                    self.in_channels, x.shape[1]
                )
            )
        if x.shape[-2] % 2 == 0 or x.shape[-1] % 2 == 0:
            raise ValueError("TRACNet requires odd patch height and width")

    def forward_features(self, x):
        self._validate_input(x)
        features = self.shallow_projection(x)
        center_y, center_x = features.shape[-2] // 2, features.shape[-1] // 2
        center_feature = features[:, :, center_y, center_x]
        center_broadcast = center_feature[:, :, None, None]
        relative = features - center_broadcast

        global_vector = self.global_encoder(features)
        relative_vector = self.local_encoder(relative, output_mode="vector")
        return torch.cat(
            (center_feature, global_vector, relative_vector), dim=1
        )

    def forward(self, x):
        return self.classifier(self.forward_features(x))
