"""Replay a published round, independently recompute policy alignment and outcomes."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from arena import count_turns, opening, verify
from core import TIMEOUT_COSTS, advance, encode, start
from search import initial_boards


def audit(path):
    report = Path(__file__).parent/'results'/f'{path.name}.json'
    if report.exists():
        for name, sha in json.loads(report.read_text())['sha256'].items():
            f = path / name
            if not f.exists() and (path/'diagnostics'/name).is_file():
                f = path/'diagnostics'/name
            if name == 'warm.pt' and not f.exists():
                f = path.parent/name
            if hashlib.sha256(f.read_bytes()).hexdigest() != sha:
                raise ValueError(f'checksum mismatch: {f}')
    result = json.loads((path/'result.json').read_text())
    selfplay = result['selfplay']
    if 'diagnostics' in result:
        from diagnostics import summary
        from league import openings
        d = result['diagnostics']
        src = json.loads((Path(__file__).parent/'results/az12-hybrid-G14-browser-2840232.json').read_text())
        starts = [p for p in openings(6,603013) for _ in range(2)]
        assert d['selected'] == selfplay['penalty']
        for name in ['continuation']+['cost-'+s for s in d['cost_trials']]:
            f = path/(name+'.json')
            if not f.exists():
                f = path/'diagnostics'/f.name
            data = json.loads(f.read_text())
            prefixes = src['actions'][:12] if name == 'continuation' else starts
            assert len(data['actions']) == len(data['areas']) == len(prefixes)
            assert all(p == g[:len(p)] for p,g in zip(prefixes,data['actions']))
            assert data['parent'] == result['parent']
            verify(data['actions'],data['areas'])
            if name == 'continuation':
                for t,row in d['continuation'].items():
                    assert summary(data,int(t)) == row
            else:
                assert data['cost'] == float(name[5:])
                assert summary(data,180) == d['cost_trials'][name[5:]]
    games = json.loads((path/'games.json').read_text())
    areas = np.array(selfplay['areas'])
    assert verify(games, areas.tolist()) == result['verified']
    for key in ('G14', 'previous', 'LV3'):
        if key not in result:
            continue
        m = result[key]
        assert len(m['actions']) == len(m['areas']) == m['games']
        for k in ('seed','games','beam_budget' if 'beam_budget' in m else 'sims','limit'):
            assert m[k] == result['G14'][k]
        for i, moves in enumerate(m['actions']):
            if i >= 2:
                assert moves[:10] == opening(m['seed'] + i//2)
        verify(m['actions'], m['areas'])
        a = np.array(m['areas'])
        diff = (a[:, 0] - a[:, 1]) * (1 - 2 * (np.arange(len(a)) % 2))
        assert m['wins'] == (diff > 0).sum() and m['losses'] == (diff < 0).sum()
        assert m['capped'] == (a[:, 0] == 0).sum()
        assert m['draws'] == ((diff == 0) & (a[:, 0] > 0)).sum()
    with np.load(path/'samples.npz') as f:
        b, pi, z, groups = [f[k] for k in ('b', 'pi', 'z', 'groups')]
        remaining = f['remaining'] if 'remaining' in f else None
        distilled = 'teacher_positions' in selfplay
        if distilled:
            teacher, weight, search_visits = (f[k] for k in ('teacher','teacher_weight','visits'))
            used = weight>0
            assert used.sum() == selfplay['teacher_positions']
            assert ((teacher>0).sum(1)>1).sum() == selfplay['teacher_competing_moves']
            assert (teacher>=0).all() and np.allclose(teacher.sum(1),used)
            assert np.allclose(weight,used*np.where(z == -selfplay['penalty'],.15,.45))
            assert not used[z == -1].any()
            assert not used[np.array(selfplay['sources'])[groups]=='forks'].any()
            illegal = encode(b)[1]<0
            assert not teacher[illegal].any() and not search_visits[illegal].any()
            assert (search_visits.sum(1)==selfplay['sims']).all()
    penalty = selfplay.get('penalty')
    if penalty is not None:
        assert penalty in TIMEOUT_COSTS and remaining is not None
        assert (z == -penalty).sum() == selfplay['capped_samples']
    if 'draw_cost' in selfplay:
        assert 0 < selfplay['draw_cost'] < 1
        assert (z == -selfplay['draw_cost']).sum() == selfplay['draw_samples']
    assert np.allclose(pi.sum(1), 1) and np.isfinite(pi).all() and pi.min() >= 0
    assert not pi[encode(b)[1] < 0].any()
    league = 'league' in selfplay
    focus = np.zeros(len(groups), dtype=bool)
    counts = pi*selfplay['sims']*(4 if league else 1)
    if not distilled:
        assert np.allclose(counts, counts.round(), atol=1e-5)
    assert len(b) == selfplay['samples']
    state = start(len(games))
    if 'starts_sha256' in selfplay:
        raw = (path/'starts.json').read_bytes()
        assert hashlib.sha256(raw).hexdigest() == selfplay['starts_sha256']
        prefixes = json.loads(raw)
        prefixes.extend([] for _ in range(len(games)-len(prefixes)))
        assert len(prefixes) == len(games)
        assert list(map(len, prefixes)) == selfplay['prefix_lengths']
        assert sum(map(len, prefixes)) == selfplay['prefix_actions']
        assert all(game[:len(p)] == p for game, p in zip(games, prefixes))
        assert sum(bool(p) for p in prefixes) == selfplay['resumed_games']
        assert np.count_nonzero(np.array(selfplay['prefix_lengths'])[groups]) == selfplay['resumed_samples']
        state = initial_boards(prefixes)
        if 'fork_comparisons' in selfplay:
            from league import compare_forks, focus_indices
            assert compare_forks(games, prefixes, areas, selfplay['sources'],
                                 selfplay['fork_at'], selfplay.get('horizon',1)) == selfplay['fork_comparisons']
            focus[focus_indices(selfplay, groups)] = True
        games = [g[len(p):] for g, p in zip(games, prefixes)]
        assert sum(map(len,games)) == selfplay['actions'] == selfplay['samples']
    clocks = np.full(len(games), selfplay['limit'])
    if league:
        clocks -= np.array([count_turns(p) for p in prefixes])
        frozen = Path(__file__).resolve().parents[1]/'models/G14.json'
        assert hashlib.sha256(frozen.read_bytes()).hexdigest() == selfplay['frozen']
        assert np.all(clocks[~np.isin(selfplay['sources'], ['stalled','forks'])] == 178)
        for name, row in selfplay['league'].items():
            idx = np.flatnonzero(np.array(selfplay['sources']) == name)
            assert len(idx) == row['games']
            a = areas[idx]
            diff = (a[:,0]-a[:,1])*(1-2*(np.arange(len(a))%2))
            assert (diff > 0).sum() == row['wins'] and (diff < 0).sum() == row['losses']
            assert (a[:,0] == 0).sum() == row['capped']
            assert ((diff == 0) & (a[:,0] > 0)).sum() == row['draws']
        families = np.array(selfplay['families'])
        training = result['training']
        valid = np.isin(np.arange(len(games)), np.array(training['validation_games']) -
                        (training['games']-len(games)))
        assert not np.intersect1d(families[valid], families[~valid]).size
        assert valid[groups].sum() == training['validation']
        if 'fork_comparisons' in selfplay:
            assert focus[~valid[groups]].sum() == training['focus_actions']
            assert (z[focus] == 1).all()
        for i, source in enumerate(families):
            if i != source:
                assert clocks[i] == 90
                assert prefixes[i] == (prefixes[source]+games[source])[:len(prefixes[i])]
    previous = np.full(len(games), -1, dtype=int)
    offset = reversals = walks = 0
    for k in range(max(map(len, games))):
        active = np.array([i for i, game in enumerate(games) if len(game) > k])
        moves = np.array([games[i][k] for i in active])
        done = (areas[active, 0] != 0) | (penalty is not None)
        selection = active[done]
        sl = slice(offset, offset+len(selection))
        assert np.array_equal(groups[sl], selection)
        assert np.array_equal(state[selection], b[sl])
        score = np.sign(areas[selection, 0] - areas[selection, 1])
        target = np.where(b[sl, 227] == 0, score, -score).astype(float)
        target[target == 0] = -selfplay.get('draw_cost', 0)
        if penalty is not None:
            target[areas[selection, 0] == 0] = -penalty
            assert np.array_equal(clocks[selection], remaining[sl])
        assert np.array_equal(z[sl], target.astype(z.dtype))
        reversals += int((moves == previous[active]).sum())
        walks += int((moves < 225).sum())
        before = state[active]
        previous[active] = np.where((moves < 225) & (before[:, 228] > 1),
                                    state[active, 225+before[:, 227]].astype(int), -1)
        indices = advance(before, moves)
        clocks[active] -= (before[:, 228] == 5)
        state[active] = before
        chosen = pi[sl][np.arange(len(selection)), indices[done]]
        if league:
            won = z[sl] == 1
            mix = np.where(focus[sl][won], .75, .25).astype(np.float32)
            if distilled:
                expected = search_visits[sl].astype(np.float32)/selfplay['sims']
                expected[won] *= 1-mix[:,None]
                expected[won,indices[done][won]] += mix
                expected += weight[sl,None]*(teacher[sl]-expected)
                assert np.allclose(expected,pi[sl],atol=1e-6)
            else:
                assert (chosen[won] >= mix).all()
                visits = pi[sl].copy()
                visits[won, indices[done][won]] -= mix
                visits[won] /= 1-mix[:,None]
                visits *= selfplay['sims']
                assert np.allclose(visits, visits.round(), atol=1e-5)
        else:
            assert (chosen > 0).all()
        offset += len(selection)
    assert offset == len(b) and np.array_equal(state[:, 229:], areas)
    assert (clocks[areas[:, 0] == 0] == 0).all() and clocks.min() >= 0
    print(path.name, 'completed', selfplay['completed'], 'positions', offset,
          'immediate returns', reversals, 'of', walks, 'walks')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('paths', type=Path, nargs='+')
    for folder in p.parse_args().paths:
        audit(folder)
