"""Resumable bounded-memory range transfer with no temporary weight copies."""
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import argparse
import time
import requests
from assets import LOCK, verify, model_dir, fetch

CHUNK = 8 * 1024 * 1024


def section(url, start, stop, size):
    for attempt in range(10):
        try:
            with requests.get(url, headers={'Range': f'bytes={start}-{stop-1}'},
                              stream=True, timeout=(10, 15)) as r:
                if r.status_code != 206 or r.headers.get('Content-Range') != f'bytes {start}-{stop-1}/{size}':
                    raise ValueError((r.status_code, r.headers.get('Content-Range')))
                now = time.monotonic()
                buf = bytearray()
                for b in r.iter_content(1024*128):
                    buf.extend(b)
                    if time.monotonic()-now > (22 + 6*attempt):
                        raise TimeoutError()
                if len(buf) == stop-start:
                    return buf
        except (requests.RequestException, TimeoutError, ValueError) as e:
            if attempt >= 3:
                print('retry', start, attempt, type(e).__name__, flush=True)
            time.sleep(min(attempt, 4))
    raise IOError('range repeatedly unavailable: '+str(start))


def segmented(name, file, host, jobs):
    size,digest = LOCK[name]['files'][file]
    p = model_dir(name)/file
    p.parent.mkdir(parents=True, exist_ok=True)
    start = p.stat().st_size if p.exists() else 0
    if start >= size:
        verify(p,size,digest)
        return
    url = '/'.join([host, LOCK[name]['repo'], 'resolve', LOCK[name]['revision'], file])
    with ThreadPoolExecutor(jobs) as pool, p.open('ab' if start else 'xb') as out:
        active = {}
        ready = {}
        pointer = start
        ts = time.monotonic()
        while start < size:
            while pointer < size and len(active)<jobs and len(ready)<jobs*4:
                nxt = min(pointer+CHUNK, size)
                active[pool.submit(section,url,pointer,nxt,size)] = pointer
                pointer = nxt
            for task in wait(active,return_when=FIRST_COMPLETED).done:
                ready[active.pop(task)] = task.result()
            while start in ready:
                block = ready.pop(start)
                out.write(block)
                start += len(block)
            if time.monotonic()-ts > 15:
                print(name,file,start,size,'queued',len(ready),flush=True)
                ts = time.monotonic()
    print('verified',verify(p,size,digest),digest,flush=True)


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--host',default='https://huggingface.co')
    a.add_argument('--jobs',type=int, default=12)
    a.add_argument('names',nargs='+',choices=LOCK)
    args = a.parse_args()
    for name in args.names:
        for f, (length,_) in sorted(LOCK[name]['files'].items(),key=lambda item:item[1][0]):
            if length<CHUNK:
                fetch(name,f,args.host)
            else:
                segmented(name,f,args.host,args.jobs)
