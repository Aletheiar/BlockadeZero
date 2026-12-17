"""Publish a named training iteration without changing the latest browser release."""
import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def command(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True, encoding='utf8').strip()


def publish(path):
    path = path.resolve()
    name = path.name
    if not re.fullmatch('az[0-9]+', name):
        raise ValueError('expected an iteration directory such as az01')
    result = json.loads((path/'result.json').read_text())
    files = [path/x for x in ('model.pt', 'optimizer.pt', 'samples.npz', 'games.json', 'result.json')]
    if 'diagnostics' in result:
        files.extend(path/'diagnostics'/name for name in
                     ('continuation.json','cost-0.3.json','cost-0.5.json','cost-1.5.json'))
    if 'starts_sha256' in result['selfplay']:
        files.append(path/'starts.json')
        assert hashlib.sha256(files[-1].read_bytes()).hexdigest() == result['selfplay']['starts_sha256']
    if (path/'initial.pt').exists():
        files.append(path/'initial.pt')
    if name == 'az01' and not (path/'initial.pt').exists():
        files.append(path.parent/'warm.pt')
    hashes = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    assert hashes['model.pt'] == result['model']
    if 'warm.pt' in hashes:
        assert hashes['warm.pt'] == result['parent']
    report = ROOT/'zero/results'/f'{name}.json'
    summary = {**result, 'sha256': hashes}
    for key in ('G14', 'previous', 'LV3'):
        if key not in result:
            continue
        summary[key] = {k:v for k,v in result[key].items() if k != 'actions'}
    content = json.dumps(summary, indent=2)+'\n'
    if report.exists() and report.read_text() != content:
        raise FileExistsError('different result already published under this name')
    if command('git', 'branch', '--show-current') != 'main' or command('git','diff','--cached','--name-only'):
        raise RuntimeError('publish from main with an empty index')
    report.parent.mkdir(exist_ok=True)
    report.write_text(content)
    if command('git', 'status', '--porcelain', '--', str(report)):
        command('git', 'add', '--', str(report))
        command('git', 'commit', '-m', f'Record {name} self-play and paired G14 evaluation', '--', str(report))
    target = command('git','log','-1','--format=%H','--',str(report))
    command('git','push','origin','main')
    tag = 'train-'+name
    match = result['G14']
    kind = 'hybrid league' if 'league' in result['selfplay'] else 'self-play'
    notes = (f"{result['selfplay']['games']} {kind} games, {result['selfplay']['samples']} positions. "
             f"Against frozen {match.get('opponent', 'G14')}, {match['wins']} wins, {match['losses']} losses, "
             f"{match['draws']} draws, {match['capped']} capped. Experimental checkpoint.")
    if 'LV3' in result:
        lv = result['LV3']
        notes += (f" Against LV3, {lv['wins']} wins, {lv['losses']} losses, "
                  f"{lv['draws']} draws, {lv['capped']} capped.")
    def release():
        return json.loads(command('gh','release','view',tag,'--json','assets,url'))
    if not command('git','ls-remote','origin','refs/tags/'+tag):
        command('gh','release','create',tag,'--target',target,'--title','BlockadeZero '+name,
                '--prerelease','--latest=false','--notes',notes,*map(str,files))
    state = release()
    have = {f['name'] for f in state['assets']}
    missing = [str(f) for f in files if f.name not in have]
    if missing:
        command('gh','release','upload',tag,*missing)
        state = release()
    actual = {f['name']:f['digest'] for f in state['assets']}
    if any(actual.get(k) != 'sha256:'+v for k,v in hashes.items()):
        raise RuntimeError('remote hash mismatch')
    print(state['url'], 'verified', len(files), 'files', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('path', type=Path)
    publish(parser.parse_args().path)
