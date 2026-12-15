"""Paired games. Use identical opening and seed when switching colors."""
import json
import subprocess
import numpy as np
from core import ROOT, advance, encode, start
from search import Predictor, search, previous_cells

JS = str(ROOT / 'zero/reference.js')


def verify(games, areas):
    out = subprocess.run(['node', JS, 'verify'], text=True, capture_output=True,
                         input=json.dumps([games, areas]))
    if out.returncode:
        raise RuntimeError(out.stderr)
    return json.loads(out.stdout)


def opening(seed):
    rng = np.random.default_rng(seed)
    b = start(1)
    moves = []
    for _ in range(10):
        ids = encode(b)[1][0, :4]
        m = int(rng.choice(ids[ids >= 0]))
        advance(b, [m])
        moves.append(m)
    return moves


def arena(model, games, sims, seed, limit, other=None, baseline='G14-browser'):
    if games % 2 or games < 2:
        raise ValueError('arena requires pairs')
    if baseline == 'G14':
        baseline = 'G14-browser'
    if other is None and baseline in ('LV3', 'G14-original'):
        subprocess.run(['node', '-e', "if(!require('./az/game').engine.playLevel) "
                        "throw Error('Original engine.js required')"], cwd=ROOT, check=True)
    ids = np.arange(games)
    boards = start(games)
    previous = np.full(games, -1, np.int32)
    records = [[] for _ in ids]
    players = [Predictor(model), Predictor(other) if other is not None else None]
    # One standard pair, then distinct randomized openings.
    for i in range(2, games):
        records[i] = opening(seed + i//2)
        for move in records[i]:
            advance(boards[i:i+1], [move])
    turns = np.array([len(g)//5 for g in records])
    workers = []
    if other is None:
        workers = [subprocess.Popen(['node', JS, baseline], text=True, stdin=subprocess.PIPE,
                                    stdout=subprocess.PIPE) for _ in range(min(4, games))]
    try:
        while True:
            active = (boards[:, 229] == 0) & (turns < limit)
            if not active.any():
                break
            owner = boards[:, 227] ^ (ids % 2)
            for player, predictor in enumerate(players):
                idx = ids[active & (owner == player)]
                if not len(idx):
                    continue
                if predictor is None:
                    for i in idx:
                        proc = workers[i % len(workers)]
                        req = dict(id=int(i), seed=seed+int(i)//2, moves=records[i])
                        print(json.dumps(req), file=proc.stdin, flush=True)
                    for i in idx:
                        proc = workers[i % len(workers)]
                        seq = json.loads(proc.stdout.readline())
                        for move in seq:
                            advance(boards[i:i+1], [move])
                        records[i].extend(seq)
                        if len(seq) < 5 and not boards[i, 229]:
                            advance(boards[i:i+1], [675])
                            records[i].append(675)
                        turns[i] += 1
                else:
                    b = boards[idx]
                    legal, pi, _ = search(b, predictor, sims, previous=previous[idx],
                                          remaining=limit-turns[idx])
                    moves = legal[np.arange(len(idx)), pi.argmax(1)]
                    previous[idx] = previous_cells(b, moves)
                    advance(b, moves)
                    boards[idx] = b
                    turns[idx] += b[:, 228] == 5
                    for i, m in zip(idx, moves):
                        records[i].append(int(m))
    finally:
        for proc in workers:
            proc.stdin.close()
        for proc in workers:
            proc.wait()
            proc.stdout.close()
    areas = boards[:, 229:].astype(int)
    verify(records, areas.tolist())
    diff = (areas[:, 0]-areas[:, 1])*(1-2*(ids%2))
    counts = dict(wins=int((diff > 0).sum()), losses=int((diff < 0).sum()),
                  draws=int(((diff == 0) & (areas[:, 0] > 0)).sum()),
                  capped=int((areas[:, 0] == 0).sum()))
    print(baseline if other is None else 'parent', counts, flush=True)
    return dict(seed=seed, sims=sims, limit=limit, games=games, **counts,
                opponent=baseline if other is None else 'parent',
                areas=areas.tolist(), actions=records)


if __name__ == '__main__':
    import argparse
    import hashlib
    from pathlib import Path
    import torch
    from core import network, restore
    p = argparse.ArgumentParser()
    p.add_argument('model', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--opponent', choices=['G14', 'G14-browser', 'G14-original', 'LV3'],
                   default='G14-browser')
    p.add_argument('--games', type=int, default=8)
    p.add_argument('--sims', type=int, default=64)
    p.add_argument('--seed', type=int, default=351003)
    p.add_argument('--limit', type=int, default=120)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    model = network('cuda')
    restore(model, args.model)
    result = arena(model, args.games, args.sims, args.seed, args.limit, baseline=args.opponent)
    result.update(model=hashlib.sha256(args.model.read_bytes()).hexdigest())
    with args.output.open('x') as f:
        json.dump(result, f)
        f.write('\n')
