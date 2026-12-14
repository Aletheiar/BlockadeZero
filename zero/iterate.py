"""Continue a local series, publishing each completed iteration before starting the next."""
import argparse
from pathlib import Path
import subprocess
import sys

from publish import ROOT, command, publish


def iterate(first, rounds, window, publish_to_github, extra):
    def folder(n):
        return ROOT / 'runs-zero' / f'az{n:02d}'
    if first < 2 or rounds < 1 or window < 1:
        raise ValueError('use run.py for the first iteration, then positive rounds and window')
    for i in range(first, first + rounds):
        if publish_to_github and command('git', 'status', '--porcelain'):
            raise RuntimeError('commit the code before running a published series')
        out = folder(i)
        if not (out/'result.json').exists():
            parent = folder(i-1)
            replay = [folder(j)/'samples.npz' for j in range(max(1, i-window+1), i)]
            cmd = [sys.executable, '-u', 'zero/run.py', str(out), '--parent', str(parent/'model.pt'),
                   '--optimizer', str(parent/'optimizer.pt'), '--seed', str(231000+i),
                   '--games', '256', '--sims', '32', '--limit', '220', '--epochs', '3',
                   '--lr', '.0003', '--replay', *map(str, replay), *extra]
            subprocess.run(cmd, cwd=ROOT, check=True)
        if publish_to_github:
            publish(out)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('first', type=int)
    p.add_argument('--rounds', type=int, default=1)
    p.add_argument('--window', type=int, default=3)
    p.add_argument('--publish', action='store_true')
    args, extra = p.parse_known_args()
    iterate(args.first, args.rounds, args.window, args.publish, extra)
