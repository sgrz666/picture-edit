"""Build a disjoint, label-free human evaluation list. No model or network calls."""
import argparse
from collections import Counter
from hashlib import file_digest, sha256
from html import escape
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PUBLIC = DATA / "human_ac4_100_public.json"
REVIEW = DATA / "private/human_review_v1.json"
REV = "f4e90e49f0ca033c5191c210735d8d3e53eed948"
CLEAN = "clean_reference"
PAIR = "paired_generated_counterpart"
# Counts are (with generated counterpart, without counterpart).
QUOTAS = {"hand": (17, 8), "head_face": (2, 5), "arm_torso": (0, 7),
          "leg_foot": (1, 6), "pose_or_reflection": (0, 4)}
NAMES = {"hand": "手、手指与腕部", "head_face": "头部与面部", "arm_torso": "手臂与躯干",
         "leg_foot": "腿脚与下肢交互", "pose_or_reflection": "动作与镜像关系",
         CLEAN: "真实照片", PAIR: "同场景生成参考"}
HAND = re.compile(r"\b(hands?|thumb\w*|fingers?|palm|wrist)\b", re.I)
BODY = re.compile(r"\b(hands?|thumb\w*|fingers?|palm|wrist|forearms?|arms?|elbows?|feet|foot|"
                  r"legs?|head|ears?|hair\w*|eyes?|shoulders?|face|mouth|chin|belly|beard)\b", re.I)
OTHER = re.compile(r"\b(cow|horse|dog|cat|doll|teddy bear|table)\b", re.I)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(test, message):
    if not test:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def save(path, data):
    """Never overwrite existing material. Identical reruns are read-only."""
    if path.exists():
        existing = path.read_bytes()
        if path.suffix in {".json", ".html"}:
            existing = existing.replace(b"\r\n", b"\n")
        require(existing == data, f"Existing file differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(data)


def key(aid, stage="human-v1"):
    return digest(f"20261226|AC4|{stage}|{aid}".encode())


def make_plan(rows, split, groups):
    tags = {i: k for k, items in groups.items() for i in items}
    require(len(tags) == sum(map(len, groups.values())) == 540, "Pool IDs overlap or changed")
    for i, k in tags.items():
        expected = "artifact" if k in QUOTAS else k
        require(rows[i]["image_role"] == expected, f"Role mismatch {i}")
    reserved = set(split["pilot_16_anon_ids"] + split["stage2_100_anon_ids"])
    require(len(reserved) == 116, "Unexpected original partitions")
    freq = Counter(r["image_sha256"] for r in rows.values())
    blocked = reserved | {i for i, r in rows.items() if freq[r["image_sha256"]] > 1}
    blocked_pairs = {rows[i]["pair_id"] for i in blocked} - {None}
    free = {i for i in tags if i not in blocked and rows[i]["pair_id"] not in blocked_pairs}

    def choose(candidates, n):
        selected = sorted(free.intersection(candidates), key=key)[:n]
        require(len(selected) == n, f"Insufficient samples for {n}")
        return selected

    paired, single = [], []
    for tag, (p, u) in QUOTAS.items():
        paired += choose([i for i in groups[tag] if rows[i]["pair_id"]], p)
        single += choose([i for i in groups[tag] if not rows[i]["pair_id"]], u)
    ref = {rows[i]["pair_id"]: i for i in groups[PAIR]}
    require(len(ref) == 119 and None not in ref, "Invalid counterpart IDs")
    # Real negatives have no positive region. Use the distractors only to balance subject matter.
    real = {True: [], False: []}
    for i in groups[CLEAN]:
        regions = [rows[i]["q2_options"][letter] for letter in "ABCD"]
        body = [x for x in regions if BODY.search(x) and not OTHER.search(x)]
        if len(body) >= 2:
            real[any(HAND.search(x) for x in body)].append(i)
    hands, rest = choose(real[True], 20), choose(real[False], 10)
    for items in (paired, single, hands, rest):
        items.sort(key=lambda i: key(i, "human-v1-batch"))

    batches = []
    for n in range(10):
        subjects = paired[2*n:2*n+2]
        batch = subjects + [ref[rows[i]["pair_id"]] for i in subjects]
        batch += single[3*n:3*n+3] + hands[2*n:2*n+2] + [rest[n]]
        batches.append(sorted(batch, key=lambda i: key(i, "human-v1-order")))
    ids = [i for batch in batches for i in batch]
    require(len(set(ids)) == len({rows[i]["image_sha256"] for i in ids}) == 100
            and set(ids) <= free, "Overlap with reserved or repeated images")
    for batch in batches:
        counts = Counter(rows[i]["image_role"] for i in batch)
        require(counts == {"artifact": 5, CLEAN: 3, PAIR: 2}, "Wrong batch composition")
        for i in batch:
            require((rows[i]["q1_answer"] is None) == (tags[i] == PAIR)
                    and all(rows[i][f"q{q}_answer"] in tuple("ABCDE") for q in (2, 3, 4)), i)
    return {"dataset": "salartvqa/SalArt-VQA", "revision": REV, "seed": 20261226,
            "name": "human_ac4_100_v1", "ids_sha256": digest("\n".join(sorted(ids)).encode()),
            "batches": batches}


def export_gallery(out, snapshot, rows, tags, plan):
    """Offline reviewer view. Export the original bytes directly from the frozen Parquet."""
    import duckdb

    lookup = {rows[i]["row_id"]: i for i in tags}
    images = {}
    for shard in read(DATA / "ac4_dataset_freeze.json")["shards"]:
        path = snapshot / shard["path"]
        with path.open("rb") as f:
            require(file_digest(f, "sha256").hexdigest() == shard["sha256"], str(path))
        cur = duckdb.connect()
        cur.execute("SELECT row_id, image.bytes, q3_overlay_image.bytes, q1_answer, "
                    "q2_answer, q3_answer, q4_answer FROM read_parquet(?)", [str(path)])
        while batch := cur.fetchmany(8):
            for row_id, photo, overlay, *gt in batch:
                if row_id not in lookup:
                    continue
                i = lookup[row_id]
                r = rows[i]
                require(gt == [r[f"q{q}_answer"] for q in range(1, 5)], i)
                require(digest(photo) == r["image_sha256"] and digest(overlay) == r["q3_overlay_sha256"], i)
                images[i] = f"original/{i}" + (".png" if photo.startswith(b"\x89PNG") else ".jpg")
                save(out / images[i], photo)
                save(out / f"overlay/{i}.png", overlay)
        cur.close()
    require(images.keys() == tags.keys(), "Missing gallery entries")
    batch_no = {i: n for n, b in enumerate(plan["batches"], 1) for i in b}
    partner = {rows[i]["pair_id"]: i for i in tags if tags[i] == PAIR}

    def tile(i):
        r, category = rows[i], tags[i]
        target = r["q4_options"][r["q4_answer"]]
        label = NAMES[category]
        if category in QUOTAS:
            label += " · " + escape(target)
        links = f'<a href="overlay/{i}.png">Q3 候选框图</a>（{r["q3_answer"]}）'
        if r["pair_id"] and category in QUOTAS:
            other = partner[r["pair_id"]]
            links += f' · <a href="{images[other]}">同场景 {other}</a>'
        note = f' · 第 {batch_no[i]} 批' if i in batch_no else ''
        return (f'<article><a href="{images[i]}"><img loading="lazy" src="{images[i]}" alt="{i}"></a>'
                f'<b>{i}{note}</b><p>{label}</p>{links}</article>')

    html = ["""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>SalArt-VQA 人物样本</title>
<style>body{font:16px/1.55 system-ui,sans-serif;background:#f7f7f3;color:#172e35;margin:3vw}
h1{font-size:1.65rem}a{color:#09665e}summary{cursor:pointer;padding:16px 0;font-weight:650}
details{border-top:1px solid #bac7bf}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,280px),1fr));gap:16px;margin-bottom:20px}
article{background:white;padding:12px;font-size:.92rem}b{display:block;margin-top:6px}
p{margin:6px 0 10px}img{width:100%;aspect-ratio:1;object-fit:contain;background:#edf1ed}</style>
<h1>SalArt-VQA · 人物样本</h1><p>仅供复核，含人工答案。点击图片查看原图。入选的 100 张已标出批次，按批浏览和按类别浏览会出现同一张图。</p>
<p>Q3 链接后的字母是官方正确选项。缺陷图下方为官方 Q4 正确描述。生成参考图只答 Q2–Q4。</p>"""]
    for title, subset in ([(f"第 {n} 批", b) for n, b in enumerate(plan["batches"], 1)]
                          + [(f"完整候选 · {title}", sorted(i for i in tags if tags[i] == k))
                             for k, title in NAMES.items()]):
        state = " open" if title == "第 1 批" else ""
        html.append(f'<details{state}><summary>{title} · {len(subset)} 张</summary><section>')
        html.extend(tile(i) for i in subset)
        html.append('</section></details>')
    save(out / "index.html", ("\n".join(html)+"\n</html>\n").encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gallery", type=Path, help="Local review folder outside the model workspace")
    parser.add_argument("--snapshot", type=Path, default=Path.home() /
                        ".cache/huggingface/hub/datasets--salartvqa--SalArt-VQA/snapshots" / REV)
    args = parser.parse_args()
    answers = read(DATA / "private/ac4_answer_map.json")
    split = read(DATA / "ac4_split_manifest_public.json")
    pool = read(REVIEW)
    require(answers["frozen_revision"] == split["frozen_revision"] == pool["revision"] == REV, "Revision drift")
    rows = answers["by_anon_id"]
    plan = make_plan(rows, split, pool["groups"])
    save(PUBLIC, (json.dumps(plan, indent=2) + "\n").encode())
    print("100 IDs, SHA256", plan["ids_sha256"])
    if args.gallery:
        tags = {i: tag for tag, ids in pool["groups"].items() for i in ids}
        export_gallery(args.gallery, args.snapshot, rows, tags, plan)
        print(args.gallery / "index.html")
