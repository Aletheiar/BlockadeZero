"""Complete the fixed AZ11 comparison schedule for one trained model."""
import argparse
import json
from collections import Counter
from pathlib import Path

from arena import arena
from check_matches import check
from core import ROOT, network, restore
from league import sha


def evaluate(folder, dest, workers):
    model = network('cuda')
    restore(model, folder/'model.pt')
    digest = sha(folder/'model.pt')
    dest.mkdir(exist_ok=True, parents=True)
    for opponent, seed, count in [('G14-browser',846271,12), ('G14-browser',451202,12), ('LV3',846271,24)]:
        path = dest / f'{folder.name}-hybrid-{opponent}-{seed}.json'
        if path.exists():
            cached = json.loads(path.read_text())
            assert cached['model'] == digest and cached['extended'] and cached['games'] == count
            assert cached['seed'] == seed and cached['limit'] == 180 and cached['opponent'] == opponent
            continue
        data = arena(model,count,0,seed,180,baseline=opponent,mode='hybrid',
                     workers_count=workers,extended=True)
        data['model'] = digest
        with path.open('x') as f:
            f.write(json.dumps(data)+'\n')


def report(folder, dest):
    run = json.loads((folder/'result.json').read_text())
    for key in ('G14','LV3'):
        data = dict(run[key],model=run['model'])
        opp = data['opponent']
        primary = dest / f"{folder.name}-hybrid-{opp}-{data['seed']}.json"
        if primary.exists():
            assert json.loads(primary.read_text()) == data
        else:
            with primary.open('x') as f:
                f.write(json.dumps(data)+'\n')
        seen, counts, unique = set(), Counter(), Counter()
        for seed in [846271,2840232]+([451202] if key=='G14' else []):
            path = dest / f'{folder.name}-hybrid-{opp}-{seed}.json'
            match = json.loads(path.read_text())
            assert match['seed'] == seed and match['opponent'] == opp
            assert match['limit'] == 180 and match['extended'] and match['mode']=='hybrid'
            all_results, fresh = check(path,run,seen)
            counts.update(all_results)
            unique.update(fresh)
        print(opp,'all',dict(counts),'distinct',dict(unique),'pairs',len(seen))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--dest',type=Path,default=ROOT/'zero/results')
    p.add_argument('--workers',type=int,default=6)
    p.add_argument('--phase',choices=('play','report','both'),default='both')
    args = p.parse_args()
    if args.phase != 'report':
        evaluate(args.folder,args.dest,args.workers)
    if args.phase != 'play':
        report(args.folder,args.dest)
