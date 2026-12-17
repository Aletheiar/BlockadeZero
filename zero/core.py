"""Native board interface and spatial two-head network."""
import ctypes as ct
import hashlib
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
PENALTY = 1.5
DRAW_COST = .1
TIMEOUT_COSTS = (.3, .5, PENALTY)


def capped_target(z):
    # Works for both numpy replay arrays and torch tensors. A loss is -1.
    return (z < -DRAW_COST) & (z != -1)


IDENTITY_RISK = (0., 1., 0., 0., 0., 0., 0.)
CACHE = ROOT / 'runs-zero'
CACHE.mkdir(exist_ok=True)
src = Path(__file__).with_name('board.cpp')
digest = hashlib.sha256(src.read_bytes()+src.with_name('territory.inc').read_bytes()).hexdigest()[:12]
lib = CACHE / (digest + ('.dll' if sys.platform == 'win32' else '.so'))
if not lib.exists():
    subprocess.run(['g++', '-std=c++17', '-O3', '-fopenmp', '-shared', str(src), '-o', str(lib)] +
                   (['-static'] if sys.platform == 'win32' else ['-fPIC']), check=True)
native = ct.CDLL(str(lib))


def ptr(array):
    assert array.flags.c_contiguous
    return ct.c_void_p(array.ctypes.data)


def start(n):
    b = np.zeros((n, 231), np.uint8)
    w = b[:, :225].reshape(n, 15, 15)
    w[:, 0] |= 1
    w[:, :, -1] |= 2
    w[:, -1] |= 4
    w[:, :, 0] |= 8
    b[:, 226] = 224
    b[:, 228] = 5
    return b


def encode(b):
    assert b.dtype == np.uint8 and b.shape == (len(b), 231)
    x = np.empty((len(b), 15, 15, 16), np.uint8)
    ids = np.empty((len(b), 21), np.int32)
    native.encode(len(b), ptr(b), ptr(x), ptr(ids))
    return x, ids


def advance(b, moves):
    moves = np.ascontiguousarray(moves, np.int32)
    assert b.dtype == np.uint8 and b.shape == (len(b), 231) and moves.shape == (len(b),)
    indices = np.empty_like(moves)
    bad = native.advance(len(b), ptr(b), ptr(moves), ptr(indices))
    if bad != -1:
        raise ValueError(f'illegal action {moves[bad]} at {bad}')
    return indices


def territory(b):
    """Measure a minimum cut after a candidate turn, from its actor's side."""
    assert b.shape == (len(b),231) and b.dtype == np.uint8 and not b[:,229].any()
    out = np.empty((len(b),6),np.int32)
    gates = np.zeros((len(b),675),np.uint8)
    native.territory(len(b),ptr(b),ptr(out),ptr(gates))
    assert (out[:,0]>0).all() and np.array_equal(out[:,0],gates.sum(1))
    return out,gates


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.block = nn.Sequential(nn.Conv2d(width, width, 3, padding=1, bias=False),
                                   nn.BatchNorm2d(width), nn.ReLU(),
                                   nn.Conv2d(width, width, 3, padding=1, bias=False),
                                   nn.BatchNorm2d(width))

    def forward(self, x):
        return torch.relu(x + self.block(x))


class Network(nn.Module):
    def __init__(self, width=48, depth=5):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(16, width, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(width), nn.ReLU(),
                                  *(Residual(width) for _ in range(depth)))
        self.policy = nn.Sequential(nn.Linear(width * 2, 96), nn.ReLU(), nn.Linear(96, 21))
        self.value = nn.Sequential(nn.Conv2d(width, 8, 1, bias=False), nn.BatchNorm2d(8),
                                   nn.ReLU(), nn.AvgPool2d(5), nn.Flatten(), nn.Linear(72, 64), nn.SiLU(),
                                   nn.Linear(64, 1), nn.Tanh())

        self.timeout = nn.Sequential(nn.Linear(width+2, 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.timeout[-1].weight)
        nn.init.constant_(self.timeout[-1].bias, -5.)
        self.draw = nn.Linear(width*2, 1)
        nn.init.zeros_(self.draw.weight)
        nn.init.constant_(self.draw.bias, -3.)
        # An identity map on older checkpoints. The deployment calibrator is
        # fitted separately on full-turn games, not on exploratory PUCT labels.
        self.register_buffer('hybrid_risk', torch.tensor(IDENTITY_RISK))
        self.register_buffer('lv3_offset', torch.zeros(()))
        self.register_buffer('cost', torch.tensor(PENALTY, dtype=torch.float64))
        self.register_buffer('strategy', torch.tensor(0))

    def forward(self, x, left):
        x = x.permute(0, 3, 1, 2).to(self.body[0].weight.dtype) / 255.
        h = self.body(x)
        local = (h * x[:, :1]).sum((2, 3))
        pooled = h.mean((2, 3))
        r = left[:, None].to(pooled.dtype)
        risk = self.timeout(torch.cat((pooled, r/120, 1/r), 1)).flatten()
        features = torch.cat((local, pooled), 1)
        return self.policy(features), self.value(h).flatten(), risk, self.draw(features).flatten()


def restore(model, path):
    state = torch.load(path, weights_only=True, map_location='cpu')
    state.setdefault('hybrid_risk', torch.tensor(IDENTITY_RISK))
    state.setdefault('lv3_offset', torch.zeros(()))
    state.setdefault('cost', torch.tensor(PENALTY, dtype=torch.float64))
    state.setdefault('strategy', torch.tensor(0))
    for head in ('timeout.', 'draw.'):
        if not any(k.startswith(head) for k in state):
            state.update({k:v for k,v in model.state_dict().items() if k.startswith(head)})
    model.load_state_dict(state)


def risk_features(x, left, logit):
    """D4-invariant features at the start of a turn. No future moves or opponent IDs."""
    r = left.float()
    walls = (x[:, :, :, 2:6].float().sum((1, 2, 3))/255 - 60)/2
    both = x[:, :, :, 9:11].float().sum((1, 2, 3))/255
    separation = (x[:, :, :, 0].float()*x[:, :, :, 7].float()).sum((1, 2))/(255*255)
    return torch.stack((torch.ones_like(r), logit.float(), (r-90)/90,
                        (walls-120)/60, (both-50)/40, separation, torch.log(r)/5), 1)


def hybrid_logit(model, x, left, logit, lv3=False):
    score = (risk_features(x, left, logit)*model.hybrid_risk.float()).sum(1)
    return score + model.lv3_offset.float() if lv3 else score


def network(device):
    return Network().to(device=device, memory_format=torch.channels_last)


def transform(x, pi, mask, symmetry):
    # Rotate clockwise, then reflect horizontally. Map output slots to input.
    k, mirror = symmetry % 4, symmetry >= 4
    if k:
        x = x.rot90(-k, (1, 2))
    if mirror:
        x = x.flip(2)
    dirs = [((-d if mirror else d) - k) % 4 for d in range(4)]
    planes = [0, 1] + [2+d for d in dirs] + list(range(6, 16))
    actions = dirs + [4+d for d in dirs] + [
        8 + 3*d + (2-r if mirror else r) for d in dirs for r in range(3)] + [20]
    return x[..., planes], pi[:, actions], mask[:, actions]
