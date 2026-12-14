"""Check rules, side changes, D4 transforms, tree targets and gradients."""
import json
import subprocess
import numpy as np
import torch

from arena import JS, verify
from core import advance, encode, network, start, transform
from search import Predictor, search, previous_cells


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
    def constant(x):
        out = np.zeros((len(x), 22), np.float32)
        out[:, 1] = 10
        out[:, -1] = .5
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

    def winning(x):
        out = constant(x)
        out[:, 7] = 100
        return out
    ids, pi, sums = search(b, winning, 8)
    assert sums[0, 7] == 8 and pi[0, 7] == 1
    advance(b, ids[:, 7])
    assert b[0, 229:].tolist() == [105, 120]


if __name__ == '__main__':
    torch.set_num_threads(2)
    torch.manual_seed(12)
    b = rules()
    symmetry(b)
    backup()
    model = network('cpu')
    ids, pi, sums = search(b[:16], Predictor(model), 16, np.random.default_rng(2))
    assert np.allclose(pi.sum(1), 1) and not pi[ids < 0].any()
    x = torch.from_numpy(encode(b[:16])[0])
    p, v = model(x)
    (p.square().mean() + v.square().mean()).backward()
    assert all(torch.isfinite(w.grad).all() for w in model.parameters())
    if torch.cuda.is_available():
        gpu = Predictor(model.cuda())
        pred = gpu(x.numpy())
        assert np.allclose(pred, gpu(x.numpy()))
        assert np.allclose(pred, gpu.forward(x.cuda()).detach().cpu().numpy(), atol=.003)
    print('OK: legal sets, D4, PUCT backup, terminal win, gradients, inference')
