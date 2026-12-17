"""Check published arena matches and count repeated opening positions across seeds."""
import argparse
from collections import Counter
import json
from pathlib import Path

from arena import opening, verify


def check(path, result, positions):
    data = json.loads(path.read_text())
    assert data['model'] == result['model']
    assert len(data['actions']) == len(data['areas']) == data['games']
    assert data['games'] % 2 == 0
    verify(data['actions'], data['areas'])
    if data.get('mode') in ('hybrid', 'beam'):
        assert data['beam_budget'] == 96
        assert 0 <= data['reranked'] <= data['decisions']
        if data['mode'] == 'beam':
            assert data['reranked'] == 0
    counts = Counter()
    fresh = Counter()
    by_side = [Counter(), Counter()]
    for i, (actions, area) in enumerate(zip(data['actions'], data['areas'])):
        if i < 2:
            start = (0, 224)
        else:
            assert actions[:10] == opening(data['seed'] + i//2)
            start = (actions[4], actions[9])
        side = i % 2
        turns = ap = 0
        for move in actions:
            ap += 1
            if move == 675 or ap == 5:
                ap = 0
                turns += 1
        assert turns + bool(ap) <= data['limit']
        if area == [0, 0]:
            assert turns == data['limit'] and not ap
            outcome = 'capped'
        else:
            diff = area[side]-area[1-side]
            outcome = 'wins' if diff > 0 else 'losses' if diff < 0 else 'draws'
        counts[outcome] += 1
        by_side[side][outcome] += 1
        if start not in positions:
            fresh[outcome] += 1
        if side:
            positions.add(start)
    for key in ('wins', 'losses', 'draws', 'capped'):
        assert data[key] == counts[key]
    print(path.name, dict(counts), 'new openings', dict(fresh),
          'first / second', *map(dict, by_side))
    return counts, fresh


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('summary', type=Path)
    p.add_argument('matches', nargs='+', type=Path)
    args = p.parse_args()
    result = json.loads(args.summary.read_text())
    seen = set()
    for path in args.matches:
        check(path, result, seen)
    print('distinct position pairs', len(seen))
