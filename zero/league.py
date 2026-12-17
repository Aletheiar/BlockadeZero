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


def generate(out, parent, historical, seed, workers=6, extended=False, branches=False, stage=0):
    out.mkdir(parents=True, exist_ok=True)
    print(torch.cuda.get_device_name(), flush=True)
    model = network('cuda')
    restore(model, parent)
    old = network('cuda')
    restore(old, historical)
    starts = openings(80, seed)
    frozen = sha(ROOT/'models/G14.json')
    batches = {}
    schedule = [
            ('g14', 'G14-browser', None, starts[:30]),
            ('self', 'G14-browser', model, starts[30:70]),
            ('lv3', 'LV3', None, starts[70:76]),
            ('historical', 'G14-browser', old, starts[76:]),
            ('stalled', 'G14-browser', None, None)]
    if stage:
        extra = 8 if stage>=16 else 0
        schedule = [('g14','G14-browser',None,starts[:12]),
                    ('self','G14-browser',model,starts[12:20]+starts[28:28+extra]),
                    ('lv3','LV3',None,starts[20:26]),
                    ('historical','G14-browser',old,starts[26:28]),
                    ('stalled','G14-browser',None,None)]
    if branches:
        schedule.append(('forks', 'G14-browser', None, None))
    for index, (name, opp, other, prefixes) in enumerate(schedule):
        source = []
        fork_size = 0
        if prefixes is None:
            source, prefixes = map(list, zip(*stalled(batches['g14']['actions'], 8 if stage else 20)))
            if name == 'forks':
                fork_size = len(prefixes)
                source, prefixes = source*2, prefixes*2
        cfg = dict(name=name, parent=sha(parent), historical=sha(historical), frozen=frozen,
                   seed=seed+index*1000, limit=180, prefixes=prefixes, source=source)
        if fork_size:
            cfg.update(seed=batches['stalled']['seed'], fork_size=fork_size)
        if extended:
            cfg['extended'] = True
        if stage:
            cfg['stage'] = stage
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
                         extended=extended, fork_size=fork_size, strategy=max(0,stage-13),
                         distill=stage>=16 and not fork_size)
            data.update(config=cfg, seconds=time.monotonic()-t)
            tmp = file.with_suffix('.tmp')
            tmp.write_text(json.dumps(data))
            tmp.replace(file)
        verify(data['actions'], data['areas'])
        batches[name] = data
        print(name, round(data['seconds'], 1), 'seconds', flush=True)
    return batches


def friendly_steps(actions, turns):
    """Offsets belonging to the branching player only, including early turn endings."""
    steps = []
    turn = ap = 0
    for k,m in enumerate(actions):
        if turn == 2*turns:
            break
        if turn%2 == 0:
            steps.append(k)
        ap += 1
        if m == 675 or ap == 5:
            turn += 1
            ap = 0
    return steps


def compare_forks(games, starts, areas, sources, fork_at, horizon=1):
    """Check the common prefix, then identify turns that won against weaker alternatives."""
    base = [i for i,s in enumerate(sources) if s == 'stalled']
    forks = [i for i,s in enumerate(sources) if s == 'forks']
    n = len(base)
    assert n and len(forks) == len(fork_at) == 2*n
    rows = []
    for j, i in enumerate(base):
        line = [i, forks[j], forks[j+n]]
        at = fork_at[j]
        assert at == fork_at[j+n]
        if at is None:
            assert all(games[k] == games[i] for k in line)
            continue
        assert at >= len(starts[i]) and count_turns(games[i][:at])%2 == j%2
        results, paths, boards = [], [], set()
        for k in line:
            assert starts[k] == starts[i] and games[k][:at] == games[i][:at]
            path = games[k][at:at+5]
            if 675 in path:
                path = path[:path.index(675)+1]
            paths.append(path)
            b = start(1)
            for m in games[k][:at+len(path)]:
                advance(b, [m])
            boards.add(b.tobytes())
            a, b = areas[k][j%2], areas[k][1-j%2]
            results.append('capped' if not a else 'win' if a>b else 'loss' if a<b else 'draw')
        assert len(boards) == 3
        rows.append(dict(games=line, offset=at, moves=paths, outcomes=results))
        if horizon>1:
            rows[-1]['steps']=[friendly_steps(games[k][at:],horizon) for k in line]
    return rows


def focus_indices(info, groups):
    """Select the branching player's actions in the chosen planning window."""
    selected = []
    for row in info['fork_comparisons']:
        if len(set(row['outcomes'])) < 2:
            continue
        for j,(g,path,outcome) in enumerate(zip(row['games'], row['moves'], row['outcomes'])):
            if outcome == 'win':
                start_at = row['offset']-info['prefix_lengths'][g]
                steps = row['steps'][j] if 'steps' in row else range(len(path))
                selected.extend(np.flatnonzero(groups == g)[start_at+np.array(steps)])
    return np.array(selected, dtype=int)


def distillation(batches, starts, b, groups, z):
    from core import encode, capped_target
    teachers = [t for d in batches.values() for t in d.get('teachers',[{}]*d['games'])]
    offset = list(map(len,starts))
    ids = encode(b)[1]
    target = np.zeros(ids.shape,np.float32)
    for i,g in enumerate(groups):
        row = teachers[g].get(str(offset[g]))
        offset[g]+=1
        if not row or z[i]==-1:
            continue
        slots = {int(m):j for j,m in enumerate(ids[i]) if m>=0}
        for move,prob in row.items():
            target[i,slots[int(move)]] += prob
    used = target.sum(1)>0
    assert np.allclose(target[used].sum(1),1)
    # Low confidence on non-terminal trajectories. No imitation of losses.
    weight = np.where(capped_target(z),.15,.45).astype(np.float32)*used
    return target, weight


def prepare(out, batches, parent, sims, seed, cost=1.5):
    """Re-search both sides with PUCT. Never copy the losing or capped policy."""
    from core import TIMEOUT_COSTS, DRAW_COST
    assert cost in TIMEOUT_COSTS
    from search import initial_boards, Predictor, search, previous_cells
    games, starts, areas, sources, families = [], [], [], [], []
    summaries = {}
    for name, data in batches.items():
        cfg = data['config']
        n = data['games']
        summaries[name] = {k:data[k] for k in ('games','seed','seconds','wins','losses','capped','draws')}
        if 'followups' in data:
            summaries[name].update(followups=data['followups'],switches=data['switches'])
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
    z = np.where(a[groups,0]==0, -cost, np.where(diff==0, -DRAW_COST, diff)).astype(np.float32)
    print('GPU PUCT reanalysis', len(b), 'positions', sims, 'simulations', flush=True)
    model = network('cuda')
    restore(model, parent)
    model.cost.fill_(cost)
    predictor = Predictor(model)
    pi = np.empty((len(b),21), np.float32)
    t = time.monotonic()
    for lo in range(0,len(b),256):
        sl = slice(lo,lo+256)
        _, pi[sl], _ = search(b[sl], predictor, sims, previous=previous[sl], remaining=remaining[sl])
        if lo % 10240 == 0:
            print('positions', lo, round(time.monotonic()-t,1), flush=True)
    # Distil successful full turns alongside the visit distribution.
    mix = np.where(z == 1, .25, 0).astype(np.float32)
    info = dict(games=n, areas=areas, completed=int((a[:,0]>0).sum()), samples=len(b), actions=len(b),
                sims=sims, penalty=cost, draw_cost=DRAW_COST, limit=180, seed=seed,
                parent=sha(parent), historical=cfg['historical'], frozen=cfg['frozen'],
                starts_sha256=hashlib.sha256(raw).hexdigest(), prefix_lengths=list(map(len,starts)),
                prefix_actions=sum(map(len,starts)), resumed_games=n, resumed_samples=len(b),
                capped_samples=int((z == -cost).sum()), draw_samples=int((z == -DRAW_COST).sum()),
                sources=sources, families=families, league=summaries,
                reanalysis_seconds=time.monotonic()-t, seconds=sum(r['seconds'] for r in batches.values())+time.monotonic()-t)
    if 'forks' in batches:
        info['fork_at'] = batches['forks']['fork_at']
        info['horizon'] = 4 if cfg.get('stage',0)>=15 else 1
        info['fork_comparisons'] = compare_forks(games, starts, areas, sources, info['fork_at'],info['horizon'])
        focus = focus_indices(info, groups)
        assert (z[focus] == 1).all()
        mix[focus] = .75
        print('distinct forks', len(info['fork_comparisons']), 'winning actions', len(focus), flush=True)
    extra = {}
    if cfg.get('stage',0)>=16:
        target, weight = distillation(batches,starts,b,groups,z)
        extra = dict(teacher=target,teacher_weight=weight,visits=np.rint(pi*sims).astype(np.uint16))
        info['teacher_positions'] = int((weight>0).sum())
        info['teacher_competing_moves'] = int(((target>0).sum(1)>1).sum())
    pi *= 1-mix[:,None]
    pi[np.arange(len(b)), actual] += mix
    if extra:
        pi = pi*(1-weight[:,None])+target*weight[:,None]
    np.savez_compressed(out/'samples.npz', b=b, pi=pi, z=z, groups=groups, remaining=remaining, **extra)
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
    p.add_argument('--branches', action='store_true')
    args = p.parse_args()
    generate(args.out, args.parent, args.historical, args.seed, args.workers, args.extended, args.branches)
