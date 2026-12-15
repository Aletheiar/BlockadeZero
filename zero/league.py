"""Generate hybrid league games without reading any evaluation records."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from arena import arena, count_turns, verify
from core import ROOT, advance, encode, network, restore, start


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def openings(n, seed):
    # One wall per side distinguishes training starts from the evaluation openings.
    rng = np.random.default_rng(seed)
    starts, seen = [], set()
    while len(starts) < n:
        b = start(1)
        path = []
        for i in range(10):
            ids = encode(b)[1][0]
            legal = ids[4:20] if i % 5 == 4 else ids[:4]
            legal = legal[legal >= 0]
            if not len(legal):
                break
            m = int(rng.choice(legal))
            advance(b, [m])
            path.append(m)
        if len(path) == 10 and not b[0, 229] and b.tobytes() not in seen:
            starts.append(path)
            seen.add(b.tobytes())
    return starts


def stalled(games, count):
    # Choose slow midgames from this training batch only. Do not look at final outcomes.
    pool = []
    for i, moves in enumerate(games):
        ap = turns = 0
        recent = []
        for j, m in enumerate(moves):
            ap += 1
            if m == 675 or ap == 5:
                turns += 1
                recent.append(sum(225 <= a < 675 for a in moves[j+1-ap:j+1]))
                ap = 0
                if turns == 90 and j+1 < len(moves):
                    pool.append((sum(recent[-20:]), i, moves[:j+1]))
                    break
    if len(pool) < count:
        raise ValueError('too few live midgames at turn 90')
    return [(i, g) for _, i, g in sorted(pool)[:count]]


def generate(out, parent, historical, seed, workers=6, extended=False):
    out.mkdir(parents=True, exist_ok=True)
    print(torch.cuda.get_device_name(), flush=True)
    model = network('cuda')
    restore(model, parent)
    old = network('cuda')
    restore(old, historical)
    starts = openings(80, seed)
    frozen = sha(ROOT/'models/G14.json')
    batches = {}
    for index, (name, opp, other, prefixes) in enumerate([
            ('g14', 'G14-browser', None, starts[:30]),
            ('self', 'G14-browser', model, starts[30:70]),
            ('lv3', 'LV3', None, starts[70:76]),
            ('historical', 'G14-browser', old, starts[76:]),
            ('stalled', 'G14-browser', None, None)]):
        source = []
        if prefixes is None:
            source, prefixes = map(list, zip(*stalled(batches['g14']['actions'], 20)))
        cfg = dict(name=name, parent=sha(parent), historical=sha(historical), frozen=frozen,
                   seed=seed+index*1000, limit=180, prefixes=prefixes, source=source)
        if extended:
            cfg['extended'] = True
        file = out/(name+'.json')
        if file.exists():
            data = json.loads(file.read_text())
            if data['config'] != cfg:
                raise ValueError('league cache mismatch')
        else:
            print('generating', name, len(prefixes), flush=True)
            t = time.monotonic()
            data = arena(model, len(prefixes), 0, cfg['seed'], cfg['limit'], other=other,
                         baseline=opp, mode='hybrid', prefixes=prefixes, workers_count=workers,
                         extended=extended)
            data.update(config=cfg, seconds=time.monotonic()-t)
            tmp = file.with_suffix('.tmp')
            tmp.write_text(json.dumps(data))
            tmp.replace(file)
        verify(data['actions'], data['areas'])
        batches[name] = data
        print(name, round(data['seconds'], 1), 'seconds', flush=True)
    return batches


def prepare(out, batches, parent, sims, seed):
    """Re-search both sides with PUCT. Never copy the losing or capped policy."""
    from core import PENALTY, DRAW_COST
    from search import initial_boards, Predictor, search, previous_cells
    games, starts, areas, sources, families = [], [], [], [], []
    summaries = {}
    for name, data in batches.items():
        cfg = data['config']
        n = data['games']
        summaries[name] = {k:data[k] for k in ('games','seed','seconds','wins','losses','capped','draws')}
        families.extend(cfg['source'] or range(len(games), len(games)+n))
        sources.extend([name]*n)
        games.extend(data['actions'])
        starts.extend(cfg['prefixes'])
        areas.extend(data['areas'])
    raw = json.dumps(starts).encode()
    (out/'starts.json').write_bytes(raw)
    (out/'games.json').write_text(json.dumps(games))
    n = len(games)
    paths = [g[len(p):] for g,p in zip(games, starts)]
    assert all(g[:len(p)] == p for g,p in zip(games, starts))
    clock = 180-np.array([count_turns(p) for p in starts], np.int32)
    state = initial_boards(starts)
    prev = np.full(n, -1, np.int32)
    rows = []
    for k in range(max(map(len, paths))):
        idx = np.array([i for i,g in enumerate(paths) if k < len(g)])
        moves = np.array([paths[i][k] for i in idx])
        b = state[idx]
        prev_next = previous_cells(b, moves)
        actual = advance(b, moves)
        rows.append((state[idx], idx, prev[idx], clock[idx], actual))
        state[idx], prev[idx] = b, prev_next
        clock[idx] -= b[:, 228] == 5
    assert np.array_equal(state[:, 229:], areas) and clock.min() >= 0
    assert (clock[state[:,229] == 0] == 0).all()
    b, groups, previous, remaining, actual = map(np.concatenate, zip(*rows))
    a = np.array(areas)
    diff = np.sign(a[:,0]-a[:,1])[groups]*(1-2*b[:,227].astype(int))
    z = np.where(a[groups,0]==0, -PENALTY, np.where(diff==0, -DRAW_COST, diff)).astype(np.float32)
    print('GPU PUCT reanalysis', len(b), 'positions', sims, 'simulations', flush=True)
    model = network('cuda')
    restore(model, parent)
    predictor = Predictor(model)
    pi = np.empty((len(b),21), np.float32)
    t = time.monotonic()
    for lo in range(0,len(b),256):
        sl = slice(lo,lo+256)
        _, pi[sl], _ = search(b[sl], predictor, sims, previous=previous[sl], remaining=remaining[sl])
        if lo % 10240 == 0:
            print('positions', lo, round(time.monotonic()-t,1), flush=True)
    # Distil successful full turns alongside the visit distribution.
    pi[z == 1] *= .75
    pi[z == 1, actual[z == 1]] += .25
    np.savez_compressed(out/'samples.npz', b=b, pi=pi, z=z, groups=groups, remaining=remaining)
    info = dict(games=n, areas=areas, completed=int((a[:,0]>0).sum()), samples=len(b), actions=len(b),
                sims=sims, penalty=PENALTY, draw_cost=DRAW_COST, limit=180, seed=seed,
                parent=sha(parent), historical=cfg['historical'], frozen=cfg['frozen'],
                starts_sha256=hashlib.sha256(raw).hexdigest(), prefix_lengths=list(map(len,starts)),
                prefix_actions=sum(map(len,starts)), resumed_games=n, resumed_samples=len(b),
                capped_samples=int((z < -1).sum()), draw_samples=int((z == -DRAW_COST).sum()),
                sources=sources, families=families, league=summaries,
                reanalysis_seconds=time.monotonic()-t, seconds=sum(r['seconds'] for r in batches.values())+time.monotonic()-t)
    (out/'selfplay.json').write_text(json.dumps(info,indent=2)+'\n')
    return info


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out', type=Path)
    p.add_argument('parent', type=Path)
    p.add_argument('historical', type=Path)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--extended', action='store_true')
    args = p.parse_args()
    generate(args.out, args.parent, args.historical, args.seed, args.workers, args.extended)
