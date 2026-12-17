"""Parallel PUCT. One leaf per game in each neural inference batch."""
import copy
import ctypes as ct
import time
import numpy as np
import torch

from core import DRAW_COST, IDENTITY_RISK, PENALTY, advance, encode, hybrid_logit, native, ptr, start

native.begin_search.restype = ct.c_void_p


class Predictor:
    def __init__(self, model, hybrid=False, lv3=False):
        self.cost = float(getattr(model, 'cost', PENALTY))
        self.lv3 = lv3
        self.hybrid = hybrid and not torch.equal(model.hybrid_risk, model.hybrid_risk.new_tensor(IDENTITY_RISK))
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

    def forward(self, x, left):
        p, v, logit, draw_logit = self.model(x, left)
        if self.hybrid:
            logit = hybrid_logit(self.model, x, left, logit, self.lv3)
        risk = logit.float().sigmoid()
        draw = (1-risk)*draw_logit.float().sigmoid()
        signed = (1-risk-draw)*v
        shared = self.cost*risk + DRAW_COST*draw
        return torch.cat((p.float(), signed[:, None], shared[:, None]), 1)

    @torch.no_grad()
    def __call__(self, x, left):
        if self.device.type == 'cpu':
            return self.forward(torch.from_numpy(x), torch.from_numpy(left)).numpy()
        size = max(8, 1 << (len(x)-1).bit_length())
        if size not in self.graphs:
            buf = torch.zeros((size, 15, 15, 16), dtype=torch.uint8, device=self.device)
            turns = torch.ones(size, dtype=torch.int32, device=self.device)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.forward(buf, turns)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = self.forward(buf, turns)
            self.graphs[size] = (buf, turns, graph, out)
        buf, turns, graph, out = self.graphs[size]
        buf[:len(x)].copy_(torch.from_numpy(x))
        turns[:len(x)].copy_(torch.from_numpy(left))
        graph.replay()
        return out[:len(x)].cpu().numpy()


def previous_cells(b, moves):
    active = (moves < 225) & (b[:, 228] > 1)
    pos = b[np.arange(len(b)), 225 + b[:, 227]]
    return np.where(active, pos.astype(np.int32), -1)


def search(b, predictor, sims, rng=None, cpuct=1.6, previous=None, remaining=None):
    n = len(b)
    assert sims > 0 and n and not b[:, 229].any()
    x, ids = encode(b)
    left = np.full(n, 220, np.int32) if remaining is None else np.array(remaining, dtype=np.int32)
    assert left.shape == (n,) and left.min() > 0
    pred = predictor(x, left)
    assert pred.shape == (n, 23) and pred.dtype == np.float32
    noise = None if rng is None else rng.gamma(.3, 1., (n, 21)).astype(np.float32)
    if previous is not None:
        assert previous.shape == (n,) and previous.dtype == np.int32
    trees = ct.c_void_p(native.begin_search(n, sims, ptr(b), ptr(pred),
                                           None if noise is None else ptr(noise),
                                           None if previous is None else ptr(previous),
                                           ptr(left), ct.c_float(getattr(predictor, 'cost', PENALTY)), ct.c_float(DRAW_COST)))
    visits = np.empty((n, 21), np.float32)
    sums = np.empty_like(visits)
    try:
        for _ in range(sims):
            count = native.leaves(trees, n, ct.c_float(cpuct), ptr(x), ptr(left))
            if count:
                pred = predictor(x[:count], left[:count])
                native.expand(trees, n, ptr(pred))
        native.stats(trees, n, ptr(visits), ptr(sums))
    finally:
        native.release(trees)
    if not np.isfinite(sums).all() or (visits.sum(1) != sims).any():
        raise RuntimeError('invalid tree statistics')
    return ids, visits / sims, sums


def initial_boards(prefixes):
    """Replay complete turns, keeping the correct player and a fresh AP budget."""
    b = start(len(prefixes))
    for k in range(max(map(len, prefixes), default=0)):
        idx = np.array([i for i, path in enumerate(prefixes) if k < len(path)])
        subset = b[idx]
        advance(subset, [prefixes[i][k] for i in idx])
        b[idx] = subset
    if b[:, 229].any() or (b[:, 228] != 5).any():
        raise ValueError('starting position must be live and at a turn boundary')
    return b


def selfplay(model, games, sims, seed, limit, prefixes=None):
    rng = np.random.default_rng(seed)
    predictor = Predictor(model)
    records = [[] for _ in range(games)]
    if prefixes:
        if len(prefixes) > games:
            raise ValueError('more starting positions than requested games')
        records[:len(prefixes)] = [list(path) for path in prefixes]
    prefix_lengths = list(map(len, records))
    b = initial_boards(records)
    side_ids = np.arange(games)
    turns = np.zeros(games, np.int32)
    areas = np.zeros((games, 2), np.int32)
    samples = []
    t = time.monotonic()
    steps = 0
    previous = None
    while len(b):
        left = limit - turns[side_ids]
        ids, pi, _ = search(b, predictor, sims, rng, previous=previous, remaining=left)
        samples.append((b.copy(), pi, side_ids, left))
        # Temperature 1 throughout training to escape reversible cycles.
        cdf = pi.cumsum(1)
        index = (cdf <= rng.random((len(b), 1))*cdf[:, -1:]).sum(1)
        moves = ids[np.arange(len(b)), index]
        for g, m in zip(side_ids, moves):
            records[g].append(int(m))
        previous = previous_cells(b, moves)
        advance(b, moves)
        turns[side_ids] += b[:, 228] == 5
        areas[side_ids] = b[:, 229:]
        steps += len(b)
        active = (b[:, 229] == 0) & (turns[side_ids] < limit)
        b, side_ids = b[active], side_ids[active]
        previous = previous[active]
        if len(samples) % 50 == 0:
            print('actions', len(samples), 'active', len(b), 'nodes/s',
                  round(steps*sims/(time.monotonic()-t)), flush=True)
    b, pi, groups, remaining = map(np.concatenate, zip(*samples))
    finished = areas[groups, 0] > 0
    z = np.sign(areas[:, 0] - areas[:, 1])[groups]*(1 - 2*b[:, 227].astype(np.int32))
    info = dict(games=games, completed=int((areas[:, 0] > 0).sum()), actions=steps,
                samples=len(b), penalty=predictor.cost, draw_cost=DRAW_COST,
                capped_samples=int((~finished).sum()), draw_samples=int((finished & (z == 0)).sum()),
                seconds=time.monotonic()-t, sims=sims, seed=seed,
                limit=limit, temperature=1, areas=areas.tolist())
    if prefixes:
        info.update(prefix_lengths=prefix_lengths, prefix_actions=sum(prefix_lengths),
                    resumed_games=sum(k > 0 for k in prefix_lengths),
                    resumed_samples=int(np.count_nonzero(np.array(prefix_lengths)[groups])))
    z = np.where(finished, np.where(z == 0, -DRAW_COST, z), -predictor.cost).astype(np.float32)
    return (b, pi, z, groups, remaining), info, records
