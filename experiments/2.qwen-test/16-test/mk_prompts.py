import json, re, pathlib
src = pathlib.Path('/home/shangguanrz/project/pic-edit/experiments/16-test/run_baseline_16test.py').read_text(encoding='utf-8')
ns = {}
m = re.search(r'^PROMPTS = \{.*?^\}', src, re.S | re.M)
exec(m.group(0), ns)
P = ns['PROMPTS']
out = {f'{lang}_{cx}': p for (lang, cx), p in P.items()}
pathlib.Path('/home/shangguanrz/project/pic-edit/experiments/16-test/prompts.json').write_text(
    json.dumps(out, indent=2, ensure_ascii=False))
print('keys:', list(out))
