"""Check rules, side changes, D4 transforms, tree targets and gradients."""
import json
import subprocess
import numpy as np
import torch

from arena import JS, arena, count_turns, verify, rank_turns, fork_choice
from calibration import calibrate
from league import openings, stalled, compare_forks, focus_indices
from core import advance, encode, network, start, transform
from search import Predictor, search, previous_cells, selfplay, initial_boards


def rules():
    rng = np.random.default_rng(861)
    games, areas, masks, samples = [], [], [], []
    for _ in range(40):
        b = start(1)
        game, masks_g = [], []
        for k in range(250):
            x, ids = encode(b)
            if k % 20 == 0:
                samples.append(b[0].copy())
            legal = sorted(int(a) for a in ids[0] if a >= 0)
            masks_g.append(legal)
            steps = [m for m in legal if m < 225]
            m = int(rng.choice(steps if steps and rng.random() < .75 else legal))
            game.append(m)
            t, ap = map(int, b[0, 227:229])
            a = advance(b, [m])[0]
            assert ids[0, a] == m
            assert b[0, 227:229].tolist() == ([1-t, 5] if ap == 1 or m == 675 else [t, ap-1])
            if b[0, 229]:
                break
        games.append(game)
        masks.append(masks_g)
        areas.append(b[0, 229:].tolist())
    print(verify(games, areas))
    ref = subprocess.check_output(['node', JS, 'legal'], text=True, input=json.dumps(games))
    assert masks == json.loads(ref)
    return np.array(samples)


def symmetry(b):
    x, ids = encode(b)
    for k in range(8):
        aug, mapping, mask = transform(torch.from_numpy(x), torch.from_numpy(ids),
                                       torch.from_numpy(ids < 0), k)
        # Reconstruct the rotated board, then check legal slots and successor features.
        board = b.copy()
        planes = aug.numpy().reshape(len(b), 225, 16)
        board[:, :225] = ((planes[:, :, 2:6] > 0) * [1, 2, 4, 8]).sum(2)
        for t in (0, 1):
            board[:, 225+t] = planes[np.arange(len(b)), :, b[:, 227]^t].argmax(1)
        xx, moves = encode(board)
        assert np.array_equal(xx, aug.numpy()) and np.array_equal(mask.numpy(), moves < 0)
        row, col = np.where(moves >= 0)
        a, c = b[row], board[row]
        advance(a, mapping.numpy()[row, col])
        advance(c, moves[row, col])
        y = transform(torch.from_numpy(encode(a)[0]), mapping, mask, k)[0]
        assert np.array_equal(y.numpy(), encode(c)[0])


def backup():
    def constant(x, left):
        out = np.zeros((len(x), 23), np.float32)
        out[:, 1] = 10
        out[:, 21] = .5
        return out
    b = start(2)
    b[1, 228] = 1
    _, pi, sums = search(b, constant, 1)
    assert np.array_equal(sums[:, 1], [.5, -.5]) and (pi[:, 1] == 1).all()
    _, _, sums = search(b[:1], constant, 6)
    assert sums[0, 1] == 1.  # four positive and two negative leaves
    moves = np.array([1, 1], np.int32)
    prev = previous_cells(b, moves)
    assert prev.tolist() == [0, -1]
    advance(b, moves)
    legal, pi, _ = search(b, constant, 32, previous=prev)
    assert legal[0, 3] == 0 and pi[0, 3] == 0
    assert previous_cells(b, np.array([225, 675])).tolist() == [-1, -1]
    # Close a bridge with one AP. Player B wins 120 to 105 after changing sides.
    b = start(1)
    b[0, 225:229] = [110, 112, 1, 1]
    for i in range(15):
        if i != 7:
            b[0, 15*i+6] |= 2
            b[0, 15*i+7] |= 8

    def winning(x, left):
        out = constant(x, left)
        out[:, 7] = 100
        return out
    ids, pi, sums = search(b, winning, 8)
    assert sums[0, 7] == 8 and pi[0, 7] == 1
    advance(b, ids[:, 7])
    assert b[0, 229:].tolist() == [105, 120]
    # Two gaps remain. Move into reach, then build both walls within 4 AP.
    b = start(1)
    b[0, 225:229] = [106, 114, 1, 4]
    for i in range(15):
        if i not in (7, 8):
            b[0, 15*i+6] |= 2
            b[0, 15*i+7] |= 8
    for _ in range(4):
        ids, pi, _ = search(b, constant, 1)
        advance(b, [ids[0, pi[0].argmax()]])
        if b[0, 229]:
            break
    assert b[0, 229:].tolist() == [105, 120]


def cutoffs():
    def passing(x, left):
        out = np.zeros((len(x), 23), np.float32)
        out[:, 20] = 100
        out[:, 21:] = [.25, .75]
        return out
    b = start(2)
    b[1, 227] = 1
    _, _, sums = search(b, passing, 1, remaining=[1, 1])
    assert (sums[:, 20] == -1.5).all()
    _, _, sums = search(b, passing, 2, remaining=[2, 2])
    # The first leaf changes sign on its .25 value, but keeps the .75 cost.
    # The second leaf reaches the cap after two passes.
    assert (sums[:, 20] == -2.5).all()
    b = start(1)
    advance(b, [225])
    b[0, 228] = 1
    ids, pi, sums = search(b, passing, 3, remaining=[1])
    # Sealing ourselves in loses (-1), still preferable to a timeout (-1.5).
    assert ids[0, 6] == 226 and pi[0, 6] == 1 and sums[0, 6] == -3
    from core import capped_target
    assert capped_target(np.array([-1.5,-1,-.5,-.3,-.1,1],np.float32)).tolist() == [True,False,True,True,False,False]
    for cost in (.3,.5):
        passing.cost = cost
        _, pi, sums = search(b,passing,3,remaining=[1])
        assert pi[0,20] == 1 and np.isclose(sums[0,20], -3*cost)
    del passing.cost
    b = start(2)
    b[:, 226] = 1
    for m in [226, 228, 227]:
        advance(b, [m, m])
    b[:, 227] = [0, 1]
    b[:, 228] = 1
    ids, pi, sums = search(b, passing, 5, remaining=[1, 1])
    # Closing the shared edge on the last AP draws. Both actors pay 0.1.
    chosen = pi.argmax(1)
    assert np.allclose(sums[np.arange(2), chosen], -.5)
    advance(b, ids[np.arange(2), chosen])
    assert (b[:, 229:] == 1).all()
    b = start(1)
    b[0, 226] = 3
    for _ in range(5):
        ids, pi, _ = search(b, passing, 2, remaining=[1])
        advance(b, [ids[0, pi[0].argmax()]])
    assert b[0, 229:].tolist() == [224, 1]


def locked_draws():
    # All thirteen historical wins against G14-original followed an empty
    # turn. Even a policy that only wants to pass must now take the draw.
    from core import ROOT
    ref = json.loads((ROOT/'zero/results/az05-g14.json').read_text())
    def passing(x, left):
        out = np.zeros((len(x), 23), np.float32)
        out[:, 20] = 100
        return out
    found = 0
    for i, moves in enumerate(ref['actions']):
        area = ref['areas'][i]
        if area[i%2] <= area[1-i%2]:
            continue
        b = start(1)
        for m in moves[:len(moves)-1-moves[::-1].index(675)]:
            advance(b, [m])
        assert b[0, 228] == 5
        for _ in range(5):
            ids, pi, sums = search(b, passing, 4)
            a = pi[0].argmax()
            assert np.isclose(sums[0, a], -.4)
            advance(b, [ids[0, a]])
            if b[0, 229]:
                break
        assert b[0, 229:].tolist() == [1, 1]
        found += 1
    assert found == 13

    # Actor can lock up their rival with the last AP, leaving a forced
    # draw. The value backed up to the attacking side must also be -0.1.
    b = start(1)
    b[0, 226] = 1
    advance(b, [228])
    b[0, 228] = 1
    def seal(x, left):
        out = np.zeros((len(x), 23), np.float32)
        out[:, 12] = 100
        return out
    ids, pi, sums = search(b, seal, 1)
    assert ids[0, 12] == 227 and np.isclose(sums[0, 12], -.1)


def curriculum(model):
    prefixes = [[1, 675], [15, 30, 45, 60, 75, 209, 675]]
    start_states = initial_boards(prefixes + [[], []])
    assert start_states[:, 227].tolist() == [1, 0, 0, 0]
    assert start_states[0, 225] == 1 and start_states[1, 226] == 209
    for invalid in ([[1]], [[225, 226]]):
        try:
            initial_boards(invalid)
        except ValueError:
            continue
        raise AssertionError('accepted a partial turn or a terminal board')
    data, info, games = selfplay(model, 4, 2, 352, 3, prefixes)
    states, _, _, groups, left = data
    assert np.array_equal(states[:4], start_states)
    assert (left[:4] == 3).all()
    assert info['prefix_lengths'] == [2, 7, 0, 0]
    assert info['resumed_samples'] == np.count_nonzero(groups < 2)
    assert len(states) + 9 == sum(map(len, games))
    assert games[0][:2] == prefixes[0] and games[1][:7] == prefixes[1]
    verify(games, info['areas'])


def turn_ranking():
    from arena import route_targets
    options0 = [dict(moves=seq,score=0.) for seq in ([1,2,675],[1,16,675],[15,675])]
    teacher = list(route_targets(options0,options0[0]))
    assert teacher == [{1:2/3,15:1/3},{2:.5,16:.5},{675:1.}]
    def options():
        return [[dict(path=[1], score=1.), dict(path=[15], score=0.)],
                [dict(path=[15, 30, 45, 60, 75], score=0.)]]

    def favor_south(x, left):
        pred = np.zeros((len(x), 23), np.float32)
        pred[:, 2] = 8
        return pred

    b = start(2)
    no_net = rank_turns(None, b, options(), [12, 12], neural=False)
    with_net = rank_turns(favor_south, b, options(), [12, 12])
    assert no_net[0]['moves'] == [1, 675]
    assert with_net[0]['moves'] == [15, 675]
    assert with_net[1]['moves'] == [15, 30, 45, 60, 75]
    assert np.array_equal(b, start(2))

    def score_after(x, left):
        pred = np.zeros((len(x), 23), np.float32)
        pred[2, 22] = 1.5
        return pred
    score_after.hybrid = True
    assert rank_turns(score_after, b[:1], options()[:1], [2])[0]['path'] == [15]
    assert rank_turns(score_after, b[:1], options()[:1], [1])[0]['path'] == [1]


def verify_cuts(boards):
    from core import territory
    stats, gates = territory(boards)
    for b, row, mask in zip(boards, stats, gates):
        closed = b.copy()
        for m in np.flatnonzero(mask):
            u = (m-225)//2
            d = 1+(m-225)%2
            assert not closed[u] & (1 << d)
            closed[u] |= 1 << d
            closed[u+(1 if d==1 else 15)] |= 1 << (d^2)
        def component(cell):
            seen = {cell}
            queue = [cell]
            for u in queue:
                for d, step in enumerate((-15,1,15,-1)):
                    if not closed[u] & (1 << d) and u+step not in seen:
                        seen.add(u+step)
                        queue.append(u+step)
            return seen
        ours, theirs = (component(int(b[225+s])) for s in (b[227]^1,b[227]))
        assert not (ours & theirs) and [len(ours),len(theirs)] == row[1:3].tolist()


def league_checks():
    from league import friendly_steps
    assert friendly_steps([675,1,675,1,2,3,4,5,675,1],2) == [0,3,4,5,6,7]
    from core import territory
    bridge = start(1)
    for row in range(15):
        if row != 7:
            u = row*15+6
            bridge[0,u] |= 2
            bridge[0,u+1] |= 8
    bridge[0,225:227] = [110,114]
    for t in (0,1):
        bridge[0,227] = t
        stats, gates = territory(bridge)
        assert stats[0,:3].tolist() == ([1,120,105] if t==0 else [1,105,120])
        assert np.flatnonzero(gates[0]).tolist() == [225+2*111]
    paths = openings(8, 721)
    assert paths == openings(8, 721)
    assert all(count_turns(p) == 2 and sum(m >= 225 for m in p) == 2 for p in paths)
    assert stalled([paths[0]+[675]*90, paths[1]], 1) == [(0, paths[0]+[675]*88)]
    b = initial_boards(paths)
    model = network('cpu')
    x = encode(b)[0]
    left = np.arange(1,9,dtype=np.int32)
    raw = Predictor(model)(x,left)
    assert np.array_equal(raw, Predictor(model,hybrid=True)(x,left))
    z = np.array([-1.5,1,-1.5,-1,-1.5,-1.5,1,-1.5])
    data = (b,None,z,np.arange(8),left)
    before = calibrate(model, data, [6,7])
    z[6:] = -1
    after = calibrate(model, data, [6,7])
    assert before['weights'] == after['weights'] and before['train_turns'] == 6
    assert np.array_equal(raw, Predictor(model)(x,left))
    assert not np.allclose(raw[:,22], Predictor(model,hybrid=True)(x,left)[:,22])
    calibrate(model, data, [6,7], lv3_groups=[1,3])
    assert model.lv3_offset.item() < 0
    assert np.all(Predictor(model,hybrid=True,lv3=True)(x,left)[:,22] <
                  Predictor(model,hybrid=True)(x,left)[:,22])
    for other in (None,model):
        match = arena(model,2,0,812,4,other=other,mode='hybrid',prefixes=paths[:2])
        assert match['capped'] == 2
        assert all(count_turns(g) == 4 for g in match['actions'])
    deep = arena(model,2,0,812,8,mode='hybrid',prefixes=paths[:2],extended=True)
    assert deep['extended'] and deep['decisions'] > 0
    verify(deep['actions'], deep['areas'])
    candidates = [dict(moves=path, score=9-i) for i,path in enumerate(
        [[225,226,675],[226,225,675],[1,675],[15,675]])]
    assert fork_choice(candidates,1) is candidates[2]
    assert fork_choice(candidates[:3],1) is None
    model.strategy.fill_(2)
    base = arena(model,2,0,812,8,mode='hybrid',prefixes=paths[:2],extended=True)
    assert base['followups']>0
    alt = arena(model,4,0,812,8,mode='hybrid',prefixes=paths[:2]*2,extended=True,fork_size=2)
    rows = compare_forks(base['actions']+alt['actions'],paths[:2]*3,base['areas']+alt['areas'],
                         ['stalled']*2+['forks']*4,alt['fork_at'])
    assert len(rows) == 2
    info = dict(fork_comparisons=rows, prefix_lengths=[10]*6)
    groups = np.tile(np.arange(6),30)
    assert not len(focus_indices(info,groups))
    rows[1]['outcomes'][1] = 'win'
    focus = focus_indices(info,groups)
    assert len(focus) == len(rows[1]['moves'][1]) and (groups[focus] == 3).all()


if __name__ == '__main__':
    torch.set_num_threads(2)
    torch.manual_seed(12)
    b = rules()
    verify_cuts(b)
    symmetry(b)
    backup()
    cutoffs()
    locked_draws()
    turn_ranking()
    league_checks()
    model = network('cpu')
    curriculum(model)
    (states, _, z, groups, left), info, moves = selfplay(model, 8, 2, 349, 2)
    assert info['capped_samples'] > 0
    for i, area in enumerate(info['areas']):
        if area == [0, 0]:
            assert (z[groups == i] == -1.5).all()
            assert set(states[groups == i, 227]) == {0, 1}
            assert set(left[groups == i]) == {1, 2}
    verify(moves, info['areas'])
    ids, pi, sums = search(b[:16], Predictor(model), 16, np.random.default_rng(2))
    assert np.allclose(pi.sum(1), 1) and not pi[ids < 0].any()
    x = torch.from_numpy(encode(b[:16])[0])
    left = np.full(len(x), 120, np.int32)
    p, v, risk, draw = model(x, torch.from_numpy(left))
    (p.square().mean() + v.square().mean() + risk.square().mean() + draw.square().mean()).backward()
    assert all(torch.isfinite(w.grad).all() for w in model.parameters())
    if torch.cuda.is_available():
        gpu = Predictor(model.cuda())
        pred = gpu(x.numpy(), left)
        assert np.allclose(pred, gpu(x.numpy(), left))
        assert np.allclose(pred, gpu.forward(x.cuda(), torch.from_numpy(left).cuda()).detach().cpu().numpy(), atol=.003)
    print('OK: legal sets, D4, PUCT, cutoff signs and labels, captures, gradients, inference')
