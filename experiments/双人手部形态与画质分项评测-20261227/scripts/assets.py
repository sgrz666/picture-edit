"""Fetch only public checkpoints. Verify pinned HF LFS hashes or Git blob IDs."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
HUB = Path('/data/shangguanrz/pic-edit-models/手脸异常评测')
LOCK = json.loads((ROOT/'data/models.lock.json').read_text())


def verify(p, size, digest):
    if p.stat().st_size != size:
        raise ValueError(f'{p.name} size {p.stat().st_size}/{size}')
    h = hashlib.sha256() if len(digest) == 64 else hashlib.sha1(b'blob %d\0' % size)
    with p.open('rb') as src:
        while block := src.read(8 << 20):
            h.update(block)
    if h.hexdigest() != digest:
        raise ValueError(f'wrong digest for {p}')
    return p


def model_dir(name):
    return HUB/name/LOCK[name]['revision']


def checked(name):
    for file, spec in LOCK[name]['files'].items():
        verify(model_dir(name)/file, *spec)
    return model_dir(name)


def fetch(name, file, host):
    import requests
    size, digest = LOCK[name]['files'][file]
    url = '/'.join((host, LOCK[name]['repo'], 'resolve', LOCK[name]['revision'], file))
    path = model_dir(name)/file
    path.parent.mkdir(exist_ok=True, parents=True)
    for attempt in range(6):
        offset = path.stat().st_size if path.exists() else 0
        if offset >= size:
            break
        try:
            with requests.get(url, headers={'Range': f'bytes={offset}-{size-1}'}, stream=True, timeout=(20, 80)) as r:
                if r.status_code not in (200, 206) or (offset and r.status_code != 206):
                    raise ValueError('status '+str(r.status_code))
                if r.status_code == 206 and not r.headers.get('Content-Range','').startswith(f'bytes {offset}-'):
                    raise ValueError('unexpected Content-Range')
                with path.open('ab' if offset else 'xb') as out:
                    for block in r.iter_content(1024**2):
                        out.write(block)
            if path.stat().st_size == size:
                break
        except (requests.RequestException, ValueError) as exc:
            print('retry', name, file, offset, type(exc).__name__, getattr(locals().get('r'), 'status_code', '-'), flush=True)
            time.sleep(2+attempt)
    print('verified', verify(path, size, digest), size, digest, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', default='https://huggingface.co')
    parser.add_argument('--only', nargs='+', default=list(LOCK))
    args = parser.parse_args()
    with ThreadPoolExecutor(6) as pool:
        tasks = [pool.submit(fetch,n,f,args.host) for n in args.only for f in LOCK[n]['files']]
        for item in as_completed(tasks):
            item.result()
