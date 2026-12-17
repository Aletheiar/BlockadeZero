"""Paired games. Use identical opening and seed when switching colors."""
import json
import subprocess
import numpy as np
from core import ROOT, PENALTY, advance, encode, start, territory
from search import Predictor, search, previous_cells, initial_boards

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


def cut_scores(stats):
    # Reach costs are lower bounds. A cut with a distant final gate can
    # require several trips, during which the opponent can change sides.
    edges, ours, theirs, near, rival, far = stats.T
    margin = np.tanh((ours-theirs)/30)
    reach = np.maximum(0,near-1)+edges
    delay = np.maximum(0,far-1)+edges
    access = np.clip((rival-near)/5,-1,1)
    return (10*margin+2*access)/(1+delay/10)+4*margin*(reach<=5)


def rank_turns(predictor, boards, groups, remaining, neural=True, strategy=0):
    """Rerank full-turn beam candidates with the trained AZ policy and value."""
    positions, actions, routes = [], [], []
    for i, options in enumerate(groups):
        for option in options:
            b = boards[i:i+1].copy()
            first = len(positions)
            seq = list(option['path'])
            if len(seq) > 5:
                raise ValueError('over budget')
            for move in seq:
                positions.append(b[0].copy())
                actions.append(int(advance(b, [move])[0]))
            if len(seq) < 5 and not b[0, 229]:
                positions.append(b[0].copy())
                actions.append(int(advance(b, [675])[0]))
                seq.append(675)
            option['moves'] = seq
            # Forced wins, draws and fallback paths have no competing line.
            if len(options) > 1:
                assert not b[0, 229] and b[0, 228] == 5
                routes.append((option, first, len(positions), i))
                positions.append(b[0].copy())
                actions.append(20)
    if routes and neural:
        x, ids = encode(np.array(positions))
        clock = np.ones(len(positions), np.int32)
        for _, lo, hi, i in routes:
            clock[lo:hi] = remaining[i]
            clock[hi] = max(1, remaining[i]-1)
        pred = predictor(x, clock)
        logits = np.where(ids >= 0, pred[:, :21], -np.inf)
        logp = logits[np.arange(len(logits)), actions] - np.logaddexp.reduce(logits, axis=1)
        for option, lo, hi, i in routes:
            # Signed value is for the opponent. Draw and timeout costs are shared.
            value = -pred[hi, 21] - pred[hi, 22]
            if remaining[i] == 1 and getattr(predictor, 'hybrid', False):
                value = -getattr(predictor, 'cost', PENALTY)
            option['score'] += 3*float(logp[lo:hi].mean()) + 16*float(value)
        if strategy:
            active = [r for r in routes if remaining[r[3]] <= 140]
            if active:
                stats, gates = territory(np.array([positions[r[2]] for r in active]))
                for j, (option, _, _, _) in enumerate(active):
                    option['gates'] = gates[j]
                    option['cut'] = stats[j]
                for (option, _, _, _), bonus in zip(active,cut_scores(stats)):
                    option['score'] += float(bonus)
    return [max(options, key=lambda z: z['score']) for options in groups]


def count_turns(moves):
    turns = ap = 0
    for m in moves:
        ap += 1
        if m == 675 or ap == 5:
            turns += 1
            ap = 0
    if ap:
        raise ValueError('prefix ends mid-turn')
    return turns


def fork_choice(options, rank):
    """Choose a distinct route only when the three-way comparison is possible."""
    ordered = sorted(options, key=lambda z: z['score'], reverse=True)
    unique = {}
    for z in ordered:
        # A different construction order with the same landing cell and walls
        # gives the opponent exactly the same board.
        steps = [m for m in z['moves'] if m < 225]
        key = (steps[-1] if steps else None, tuple(sorted(m for m in z['moves'] if 225 <= m < 675)))
        unique.setdefault(key, z)
    return list(unique.values())[rank] if len(unique) >= 3 else None


def sustain(options, plan):
    """Prefer following an existing boundary while its territory stays favourable."""
    if plan is None or len(options)<2 or 'cut' not in options[0]:
        return
    target, _, style = plan
    for z in options:
        width, ours, theirs, near, rival, _ = z['cut']
        covered = sum(int(target[m]) for m in z['moves'] if 225 <= m < 675)
        overlap = np.count_nonzero(z['gates'] & target)
        if ours <= theirs or not (overlap or covered):
            continue
        # Distinct continuations stress construction or reaching the gate first.
        build = (4., 8., 2.)[style]*min(2, covered)
        race = (1., .5, 2.)[style]*np.clip(rival-near,-3,3)
        z['score'] += float(build+race+3*overlap/width)


def next_plan(chosen, previous, style=0):
    if 'cut' not in chosen:
        return None
    if previous is None:
        return chosen['gates'], 3, style
    target, left, mode = previous
    if left <= 1:
        return None
    return target, left-1, mode


def route_targets(options, chosen, temperature=6.):
    """Posterior move probabilities conditional on the prefix actually played."""
    scores = np.array([r['score'] for r in options],dtype=float)
    weights = np.exp(np.clip((scores-scores.max())/temperature,-60,0))
    live = list(zip(options,weights))
    for step,action in enumerate(chosen['moves']):
        mass = {}
        for route,weight in live:
            move = route['moves'][step]
            mass[move] = mass.get(move,0.)+float(weight)
        total = sum(mass.values())
        yield {m:v/total for m,v in mass.items()}
        live = [(r,w) for r,w in live if r['moves'][step]==action and len(r['moves'])>step+1]


def arena(model, games, sims, seed, limit, other=None, baseline='G14-browser', mode='puct',
          prefixes=None, workers_count=4, extended=False, fork_size=0, strategy=None, distill=False):
    if strategy is None:
        strategy = int(model.strategy)
    if games % 2 or games < 2:
        raise ValueError('arena requires pairs')
    if baseline == 'G14':
        baseline = 'G14-browser'
    if fork_size and (fork_size < 2 or fork_size%2 or games != 2*fork_size or
                      mode != 'hybrid' or other is not None or baseline != 'G14-browser' or
                      prefixes is None or prefixes[:fork_size] != prefixes[fork_size:]):
        raise ValueError('forks require two identical, even batches against G14')
    fork_at = [None]*games
    plans = [[None]*games for _ in range(2)]
    followups = switches = 0
    reranked = decisions = 0
    if other is None and baseline in ('LV3', 'G14-original'):
        subprocess.run(['node', '-e', "if(!require('./az/game').engine.playLevel) "
                        "throw Error('Original engine.js required')"], cwd=ROOT, check=True)
    ids = np.arange(games)
    previous = np.full(games, -1, np.int32)
    if prefixes is None:
        prefixes = [[] if i < 2 else opening(seed+i//2) for i in range(games)]
    if len(prefixes) != games or workers_count < 1:
        raise ValueError('invalid opening or worker count')
    records = [list(g) for g in prefixes]
    teachers = [{} for _ in records]
    boards = initial_boards(records)
    turns = np.array([count_turns(g) for g in records])
    if turns.max() >= limit:
        raise ValueError('no turns left for training')
    first = Predictor(model, hybrid=mode == 'hybrid', lv3=other is None and baseline == 'LV3')
    players = [first, first if other is model else
               Predictor(other, hybrid=mode == 'hybrid') if other is not None else None]
    workers = []
    if other is None or mode != 'puct':
        workers = [subprocess.Popen(['node', JS, baseline], text=True, stdin=subprocess.PIPE,
                                    stdout=subprocess.PIPE) for _ in range(min(workers_count, games))]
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
                if predictor is None or mode != 'puct':
                    planning = predictor is not None
                    for i in idx:
                        proc = workers[i % len(workers)]
                        slot = int(i) % (fork_size or games)
                        req = dict(id=int(i), seed=seed+slot//2, moves=records[i], plans=planning)
                        if planning and (player == 0 or other is model) and extended:
                            left = int(limit-turns[i])
                            req.update(deep=5 <= left <= 120, last=left == 1)
                        print(json.dumps(req), file=proc.stdin, flush=True)
                    replies = [json.loads(workers[i % len(workers)].stdout.readline()) for i in idx]
                    if planning:
                        style = strategy if player==0 or other is model else int(other.strategy)
                        choices = rank_turns(predictor, boards[idx], replies, limit-turns[idx],
                                             neural=mode == 'hybrid',
                                             strategy=style)
                        if style >= 2:
                            for j,i in enumerate(idx):
                                plan = plans[player][i]
                                if plan is not None:
                                    followups += 1
                                    sustain(replies[j],plan)
                                    best = max(replies[j],key=lambda z:z['score'])
                                    switches += int(best is not choices[j])
                                    choices[j] = best
                        if fork_size:
                            for j, i in enumerate(idx):
                                if fork_at[i] is not None:
                                    continue
                                alt = fork_choice(replies[j], 1+int(i)//fork_size)
                                if alt is not None:
                                    choices[j] = alt
                                    fork_at[i] = len(records[i])
                        if style >= 2:
                            for j,i in enumerate(idx):
                                forked = fork_size and fork_at[i] == len(records[i])
                                prior = None if forked else plans[player][i]
                                direction = 1+int(i)//fork_size if forked else 0
                                plans[player][i] = next_plan(choices[j],prior,direction)
                        if distill and (player==0 or other is model):
                            for j,i in enumerate(idx):
                                for k,mass in enumerate(route_targets(replies[j],choices[j])):
                                    teachers[i][str(len(records[i])+k)] = mass
                        decisions += len(choices)
                        reranked += sum(c is not group[0] for c, group in zip(choices, replies))
                        replies = [c['moves'] for c in choices]
                    for i, seq in zip(idx, replies):
                        for move in seq:
                            advance(boards[i:i+1], [move])
                        records[i].extend(seq)
                        if len(seq) < 5 and not boards[i, 229] and not planning:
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
    budget = dict(sims=sims) if mode == 'puct' else dict(beam_budget=96, reranked=reranked,
                                                         decisions=decisions)
    if fork_size:
        budget.update(fork_at=fork_at)
    if distill:
        budget['teachers'] = teachers
    if strategy >= 2:
        budget.update(followups=followups, switches=switches)
    return dict(seed=seed, mode=mode, limit=limit, games=games, extended=extended, strategy=strategy,
                cost=first.cost, **counts, **budget,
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
    p.add_argument('--mode', choices=['puct', 'hybrid', 'beam'], default='puct')
    p.add_argument('--extended', action='store_true')
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    model = network('cuda')
    restore(model, args.model)
    result = arena(model, args.games, args.sims, args.seed, args.limit,
                   baseline=args.opponent, mode=args.mode, extended=args.extended)
    result.update(model=hashlib.sha256(args.model.read_bytes()).hexdigest())
    with args.output.open('x') as f:
        json.dump(result, f)
        f.write('\n')
