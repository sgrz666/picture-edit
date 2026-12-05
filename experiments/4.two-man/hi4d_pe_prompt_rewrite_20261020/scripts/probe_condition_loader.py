"""Read the conditions produced by the isolated lock->promote chain through the real loader.

`promote('hi4d')` only writes files; the training and inference paths consume them through
`conditioning.read_condition`, which enforces the text-vs-image-order gate for any condition that
carries `person_order`. Until now that consumer had only ever been exercised against the old pilot
conditions and hand-injected mutations -- never against conditions the fixed pipeline actually built.
"""
import hashlib
import json
import sys
from pathlib import Path

REPO = Path('/home/shangguanrz/project/pic-edit')
OUT = Path('/data/shangguanrz/_probe_lock_to_promote_20261028/data/native_v5_v1')
sys.path.insert(0, str(REPO))
from src.pose_control.qwen21_full.native_v5 import conditioning  # noqa: E402

conditions = sorted(OUT.glob('*_qwen.json'))
print('conditions to load:', len(conditions))
if not conditions:
    print('the chain probe has not been run yet -- nothing to verify')
    sys.exit(1)

failures = 0
for path in conditions:
    blob = path.read_bytes()
    sha = hashlib.sha256(blob).hexdigest()
    spec = json.loads(blob.decode('utf-8'))
    order = spec.get('person_order')
    roles = [i['role'] for i in spec['images']]
    try:
        loaded = conditioning.read_condition({'path': str(path), 'sha256': sha})
    except Exception as error:
        failures += 1
        print('  LOAD FAILED', path.name, type(error).__name__, str(error)[:220])
        continue
    # The load itself is the assertion; what shape the loader hands back is reported, not assumed.
    text = None
    if isinstance(loaded, dict):
        text = (loaded.get('prompt') or {}).get('text') if isinstance(loaded.get('prompt'), dict) \
            else loaded.get('prompt')
    elif hasattr(loaded, 'prompt'):
        text = loaded.prompt if isinstance(loaded.prompt, str) else getattr(
            loaded.prompt, 'text', None)
    same = (text == spec['prompt']['text']) if isinstance(text, str) else None
    print('  loaded', path.name.replace('_qwen.json', ''),
          '| returned', type(loaded).__name__, '| roles', roles,
          '| slot0', (order or {}).get('slot0_identity'),
          '| prompt text identical to file:', same)
    if same is False:
        failures += 1

print('LOADER OK' if failures == 0 else f'LOADER PROBLEMS: {failures}')
sys.exit(1 if failures else 0)
