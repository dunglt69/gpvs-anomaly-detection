"""Residual 1D CNN, [batch, channels, 32] -> logits (normal, fault). 226,818 parameters at 130 channels."""
import numpy as np
import torch
from torch import nn


def resolve_device(requested='auto'):
    """Select CUDA GPU 0 automatically, falling back to CPU when CUDA is unavailable."""
    if requested == 'auto':
        requested_device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    else:
        requested_device = requested
    device = torch.device(requested_device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        print(f'CUDA unavailable; requested {device}, falling back to CPU.', flush=True)
        device = torch.device('cpu')
    if device.type == 'cuda':
        if device.index is None:
            device = torch.device('cuda:0')
        torch.cuda.set_device(device)
        print(f'Device: {device} ({torch.cuda.get_device_name(device)})', flush=True)
    else:
        print(f'Device: {device}' + (' (CUDA unavailable)' if requested == 'auto' else ''), flush=True)
    return device


class ResidualBlock(nn.Module):
    def __init__(self, incoming, outgoing, stride):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(incoming, outgoing, 3, stride=stride, padding=1, bias=False), nn.GroupNorm(8, outgoing), nn.ReLU(),
            nn.Conv1d(outgoing, outgoing, 3, padding=1, bias=False), nn.GroupNorm(8, outgoing))
        self.skip = nn.Identity() if incoming == outgoing and stride == 1 else nn.Sequential(
            nn.Conv1d(incoming, outgoing, 1, stride=stride, bias=False), nn.GroupNorm(8, outgoing))

    def forward(self, x):
        return torch.relu(self.body(x) + self.skip(x))


class BinaryCNN1D(nn.Module):
    def __init__(self, in_channels, hidden_features=64, dropout=.1):
        super().__init__()
        self.in_channels = in_channels
        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels, 64, 5, padding=2, bias=False), nn.GroupNorm(8, 64), nn.ReLU(),
            ResidualBlock(64, 64, 1), ResidualBlock(64, 96, 2), ResidualBlock(96, 128, 2), nn.AdaptiveAvgPool1d(1))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(128, hidden_features), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(hidden_features, 2))

    def forward(self, x):
        if x.ndim != 3 or x.shape[1] != self.in_channels:
            raise ValueError(f'expected [batch,{self.in_channels},time]')
        return self.head(self.encoder(x))


def feature_dropout(x, probability, group_sizes=(4, 3), n_variables=13, trailing_channels=0):
    """Drop each variable's score channels across `group_sizes`, leaving `trailing_channels` intact."""
    if not 0.0 <= probability < 1.0:
        raise ValueError(f'feature_dropout probability must be in [0, 1), got {probability}')
    if trailing_channels < 0:
        raise ValueError(f'trailing_channels must be >= 0, got {trailing_channels}')
    drop_channels = n_variables * sum(group_sizes)
    expected = drop_channels + trailing_channels
    if x.shape[1] != expected:
        raise ValueError(
            f'feature_dropout expected {expected} channels for group_sizes={tuple(group_sizes)}, '
            f'n_variables={n_variables}, trailing_channels={trailing_channels}, got {x.shape[1]}'
        )
    if probability == 0 or drop_channels == 0:
        return x
    keep = (torch.rand(len(x), n_variables, 1, device=x.device) >= probability).to(x.dtype)
    mask = torch.cat([keep.repeat_interleave(size, dim=1) for size in group_sizes], dim=1)
    dropped = x[:, :drop_channels] * mask / (1.0 - probability)
    return dropped if trailing_channels == 0 else torch.cat([dropped, x[:, drop_channels:]], dim=1)


@torch.inference_mode()
def predict_proba(model, x, device, batch=512):
    """p(fault) for every row."""
    model.eval()
    if not len(x):
        return np.zeros(0, dtype=np.float32)
    return torch.cat([model(torch.as_tensor(x[i:i + batch], device=device)).softmax(1)[:, 1].cpu()
                      for i in range(0, len(x), batch)]).numpy()
