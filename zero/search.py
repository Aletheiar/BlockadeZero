"""Parallel PUCT. One leaf per game in each neural inference batch."""
import copy
import ctypes as ct
import time
import numpy as np
import torch

from core import advance, encode, native, ptr, start

native.begin_search.restype = ct.c_void_p


class Predictor:
    def __init__(self, model):
        self.device = next(model.parameters()).device
        self.model = copy.deepcopy(model).eval()
        self.graphs = {}
        if self.device.type == 'cuda':
            self.model.half()
            for mod in list(self.model.modules()):
                if isinstance(mod, torch.nn.Sequential):
                    for i in range(1, len(mod)):
                        if isinstance(mod[i], torch.nn.BatchNorm2d):
                            mod[i-1] = torch.nn.utils.fuse_conv_bn_eval(mod[i-1], mod[i])
                            mod[i] = torch.nn.Identity()

    def forward(self, x):
        p, v = self.model(x)
        return torch.cat((p, v[:, None]), 1).float()

    @torch.no_grad()
    def __call__(self, x):
        if self.device.type == 'cpu':
            return self.forward(torch.from_numpy(x)).numpy()
        size = max(8, 1 << (len(x)-1).bit_length())
        if size not in self.graphs:
            buf = torch.zeros((size, 15, 15, 16), dtype=torch.uint8, device=self.device)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.forward(buf)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = self.forward(buf)
            self.graphs[size] = (buf, graph, out)
        buf, graph, out = self.graphs[size]
        buf[:len(x)].copy_(torch.from_numpy(x))
        graph.replay()
        return out[:len(x)].cpu().numpy()


def search(b, predictor, sims, rng=None, cpuct=1.6):
    n = len(b)
    assert sims > 0 and n and not b[:, 229].any()
    x, ids = encode(b)
    pred = predictor(x)
    noise = None if rng is None else rng.gamma(.3, 1., (n, 21)).astype(np.float32)
    trees = ct.c_void_p(native.begin_search(n, sims, ptr(b), ptr(pred),
                                           None if noise is None else ptr(noise)))
    visits = np.empty((n, 21), np.float32)
    sums = np.empty_like(visits)
    try:
        for _ in range(sims):
            count = native.leaves(trees, n, ct.c_float(cpuct), ptr(x))
            if count:
                pred = predictor(x[:count])
                native.expand(trees, n, ptr(pred))
        native.stats(trees, n, ptr(visits), ptr(sums))
    finally:
        native.release(trees)
    if not np.isfinite(sums).all() or (visits.sum(1) != sims).any():
        raise RuntimeError('invalid tree statistics')
    return ids, visits / sims, sums


def selfplay(model, games, sims, seed, limit):
    rng = np.random.default_rng(seed)
    predictor = Predictor(model)
    b = start(games)
    records = [[] for _ in b]
    side_ids = np.arange(games)
    turns = np.zeros(games, np.int32)
    areas = np.zeros((games, 2), np.int32)
    samples = []
    t = time.monotonic()
    steps = 0
    while len(b):
        ids, pi, _ = search(b, predictor, sims, rng)
        samples.append((b.copy(), pi, side_ids))
        # Retain some exploration late in the game to escape reversible cycles.
        weights = np.where(turns[side_ids, None] < 12, pi, pi**3)
        cdf = weights.cumsum(1)
        index = (cdf <= rng.random((len(b), 1))*cdf[:, -1:]).sum(1)
        moves = ids[np.arange(len(b)), index]
        for g, m in zip(side_ids, moves):
            records[g].append(int(m))
        advance(b, moves)
        turns[side_ids] += b[:, 228] == 5
        areas[side_ids] = b[:, 229:]
        steps += len(b)
        active = (b[:, 229] == 0) & (turns[side_ids] < limit)
        b, side_ids = b[active], side_ids[active]
        if len(samples) % 50 == 0:
            print('actions', len(samples), 'active', len(b), 'nodes/s',
                  round(steps*sims/(time.monotonic()-t)), flush=True)
    b, pi, groups = map(np.concatenate, zip(*samples))
    finished = areas[groups, 0] > 0
    z = np.sign(areas[:, 0] - areas[:, 1])[groups]*(1 - 2*b[:, 227].astype(np.int32))
    info = dict(games=games, completed=int((areas[:, 0] > 0).sum()), actions=steps,
                samples=int(finished.sum()), seconds=time.monotonic()-t, sims=sims, seed=seed,
                limit=limit, areas=areas.tolist())
    return (b[finished], pi[finished], z[finished].astype(np.float32), groups[finished]), info, records
