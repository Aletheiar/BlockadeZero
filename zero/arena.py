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


def arena(model, games, sims, seed, limit, other=None):
    if games % 2 or games < 2:
        raise ValueError('arena requires pairs')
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
    proc = None
    if other is None:
        proc = subprocess.Popen(['node', JS], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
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
                        req = dict(id=int(i), seed=seed+int(i)//2, moves=records[i])
                        print(json.dumps(req), file=proc.stdin, flush=True)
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
                    legal, pi, _ = search(b, predictor, sims, previous=previous[idx])
                    moves = legal[np.arange(len(idx)), pi.argmax(1)]
                    previous[idx] = previous_cells(b, moves)
                    advance(b, moves)
                    boards[idx] = b
                    turns[idx] += b[:, 228] == 5
                    for i, m in zip(idx, moves):
                        records[i].append(int(m))
    finally:
        if proc:
            proc.stdin.close()
            proc.wait()
            proc.stdout.close()
    areas = boards[:, 229:].astype(int)
    verify(records, areas.tolist())
    diff = (areas[:, 0]-areas[:, 1])*(1-2*(ids%2))
    counts = dict(wins=int((diff > 0).sum()), losses=int((diff < 0).sum()),
                  draws=int(((diff == 0) & (areas[:, 0] > 0)).sum()),
                  capped=int((areas[:, 0] == 0).sum()))
    print('G14' if other is None else 'parent', counts, flush=True)
    return dict(seed=seed, sims=sims, limit=limit, games=games, **counts,
                areas=areas.tolist(), actions=records)
