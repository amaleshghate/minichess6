"""AlphaZero-style residual policy/value network."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .encode import NUM_PLANES, NUM_MOVE_PLANES, NUM_ACTIONS
from .game import SIZE


class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c)

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return F.relu(x + y)


class AZNet(nn.Module):
    """Input (B, 16, 6, 6) -> policy logits (B, 2052), value (B,) in [-1, 1]
    (value is from the point of view of the side to move)."""

    def __init__(self, channels=48, blocks=5, value_hidden=64):
        super().__init__()
        self.config = dict(channels=channels, blocks=blocks, value_hidden=value_hidden)
        c = channels
        self.stem = nn.Conv2d(NUM_PLANES, c, 3, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(c)
        self.tower = nn.Sequential(*[ResBlock(c) for _ in range(blocks)])
        # policy head: conv3x3 -> conv1x1 to 57 move-type planes
        self.p_conv = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.p_bn = nn.BatchNorm2d(c)
        self.p_out = nn.Conv2d(c, NUM_MOVE_PLANES, 1, bias=True)
        # value head: conv1x1 -> 4 planes -> fc -> fc -> tanh
        self.v_conv = nn.Conv2d(c, 4, 1, bias=False)
        self.v_bn = nn.BatchNorm2d(4)
        self.v_fc1 = nn.Linear(4 * SIZE * SIZE, value_hidden)
        self.v_fc2 = nn.Linear(value_hidden, 1)

    def forward(self, x):
        x = F.relu(self.stem_bn(self.stem(x)))
        x = self.tower(x)
        p = F.relu(self.p_bn(self.p_conv(x)))
        p = self.p_out(p).flatten(1)                 # (B, 57*36): index = plane*36 + square
        v = F.relu(self.v_bn(self.v_conv(x))).flatten(1)
        v = F.relu(self.v_fc1(v))
        v = torch.tanh(self.v_fc2(v)).squeeze(1)
        return p, v


def save_checkpoint(path, net, optimizer=None, extra=None):
    data = {'config': net.config, 'state_dict': net.state_dict()}
    if optimizer is not None:
        data['optimizer'] = optimizer.state_dict()
    if extra:
        data.update(extra)
    torch.save(data, path)


def load_checkpoint(path, device='cpu'):
    data = torch.load(path, map_location=device, weights_only=False)
    net = AZNet(**data['config']).to(device)
    net.load_state_dict(data['state_dict'])
    return net, data


assert NUM_ACTIONS == NUM_MOVE_PLANES * SIZE * SIZE
