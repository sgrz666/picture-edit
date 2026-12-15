"""Read-only status of a pilot snapshot, runnable with system Python."""
import json
from pathlib import Path

root = Path(__file__).resolve().parent
job_name = 'train' if (root/'train.pid').exists() else 'pilot'

def alive(name):
    pid_file = root / (name + '.pid')
    if not pid_file.exists():
        return False
    proc = Path('/proc') / pid_file.read_text().strip()
    try:
        return (proc / 'cwd').resolve(strict=True) == root and (proc / 'stat').read_text().split()[2] != 'Z'
    except OSError:
        return False

def tail(name):
    path = root / (name + '.log')
    if path.is_file():
        with path.open('rb') as f:
            f.seek(max(0, path.stat().st_size - 2048))
            lines = f.read().decode(errors='replace').splitlines()
        print(name, *lines[-3:], sep='\n')

marks = sorted(root.glob('to-*/checkpoint-*/.commit.json'))
plan = json.loads((root/'plan.json').read_text()) if (root/'plan.json').exists() else {}
step = max((int(m.parent.name.split('-')[1]) for m in marks), default=plan.get('start_step',0))
print('GPU 1 |', 'running' if alive(job_name) else 'stopped',
      '| checkpoint', str(step)+'/50', '| rejected', len(list(root.glob('to-*/batch-*/rejected.json'))),
      '| skipped', len(list(root.glob('to-*/batch-*/skipped.json'))))
for job, result in [('trust','trust.json'), ('pool2','pool.json')]:
    if not plan and not (root/result).exists():
        print(job, 'running' if alive(job) else 'pending or failed')
        tail(job)
if (root/'plan.json').exists():
    print({k:len(v) for k,v in json.loads((root/'plan.json').read_text())['pool'].items()})
elif (root/'pool.json').exists():
    print({k:len(v) for k,v in json.loads((root/'pool.json').read_text()).items()})
print('Finished gates and evaluations', [p.name for p in sorted(root.glob('completed-*.json'))])
tail(job_name)
