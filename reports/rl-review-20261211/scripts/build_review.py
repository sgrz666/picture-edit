#!/usr/bin/env python3
"""Render read-only review boards from the frozen XHS dual RL run."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
import statistics as st
import sys
from zoneinfo import ZoneInfo

from PIL import Image, ImageDraw, ImageFont, ImageOps


FONT_ROOT = Path("/usr/share/fonts/opentype/noto")
INK, MUTED, LINE = "#162A38", "#506775", "#DFE6EA"
POS, NEG = "#157656", "#AE4A43"
ROLES = {"source": "Source A", "combined_pose": "目标合并骨架", "person_0_pose": "人物 0 骨架", "person_1_pose": "人物 1 骨架"}
METRICS = ("pose", "hands", "hands_gesture", "identity", "worst_person_identity",
           "binding", "background", "spatial_face", "spatial_hand", "two_person_detection_rate")
ARMS = (("segment-001", 1, 65, 68), ("segment-002", 66, 115, 119), ("segment-003", 116, 130, 133))


@lru_cache
def font(size, bold=False):
    name = "NotoSansCJK-Bold.ttc" if bold else "NotoSansCJK-Regular.ttc"
    return ImageFont.truetype(str(FONT_ROOT / name), size, index=2)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def image(ref, verify=False):
    path = Path(ref["path"])
    if verify:
        raw = path.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == ref["sha256"], path
        source = io.BytesIO(raw)
    else:
        source = path
    with Image.open(source) as im:
        return im.convert("RGB")


def number(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}"


def text(draw, xy, value, size=18, *, bold=False, color=INK):
    draw.text(xy, value, font=font(size, bold), fill=color)


def board(width, height, title, subtitle):
    im = Image.new("RGB", (width, height), "#F8FAFB")
    d = ImageDraw.Draw(im)
    text(d, (28, 15), title, 31, bold=True)
    text(d, (29, 58), subtitle, 16, color=MUTED)
    d.line((28, 88, width - 28, 88), fill=LINE, width=2)
    return im, d


def tile(im, d, source, x, y, w, h, color=LINE):
    d.rectangle((x, y, x + w - 1, y + h - 1), fill="#EEF2F5", outline=color, width=2)
    pic = ImageOps.contain(source, (w - 6, h - 6), Image.Resampling.LANCZOS)
    im.paste(pic, (x + (w - pic.width) // 2, y + (h - pic.height) // 2))


def save(im, path, quality=87):
    with path.open("xb") as stream:
        im.save(stream, format="JPEG", quality=quality, optimize=True)


def display_pair(group):
    return group["pair_id"]


def review_detail(item, out):
    u, seg, event, rolled_back = item
    name = f"u{u:03d}-{seg}.jpg"
    im, d = board(2072, 1018, f"U{u:03d}  {seg}" + ("  回滚批次" if rolled_back else ""),
                  "2 组 × 8 张，优势带正负号。ID = GlintR100，H42 = SDPose 手部，手 VLM = 局部解剖质量。")
    for g, (group, adv) in enumerate(zip(event["groups"], event["advantages"])):
        y = 103 + g * 448
        text(d, (29, y), f"第 {g} 组   {display_pair(group)}", 23, bold=True)
        condition = read(Path(group["condition"]["path"]))
        for j, ref in enumerate(condition["images"]):
            x = 29 + j * 150
            tile(im, d, image(ref["file"]), x, y + 35, 139, 109)
            text(d, (x + 4, y + 143), ROLES.get(ref["role"], ref["role"]), 15, color=MUTED)
        for j, (c, a) in enumerate(zip(group["candidates"], adv)):
            x = 29 + j * 253
            color = POS if a > 0 else NEG
            tile(im, d, image(c["image"]), x, y + 176, 245, 207, color)
            text(d, (x + 4, y + 386), f"#{j}   {a:+.3f}", 20, bold=True, color=color)
            rw = c["reward"]
            text(d, (x + 4, y + 414),
                 f"ID {number(rw.get('identity'))}    H42 {number(rw.get('hands'))}    手 VLM {number(rw.get('spatial_hand'))}",
                 14, color=MUTED)
    save(im, out / ("rolled-back" if rolled_back else "details") / name)


def overview(items, out):
    lo, hi = items[0][0], items[-1][0]
    im, d = board(1980, 106 + 127 * len(items), f"候选总览  U{lo:03d}–U{hi:03d}",
                  "每行 1 次有效更新。左 8 张为第 0 组，右 8 张为第 1 组。绿色 + 表示实际优势为正。")
    for i, (u, seg, event, _) in enumerate(items):
        y = 101 + 127 * i
        text(d, (28, y + 29), f"U{u:03d}", 24, bold=True)
        text(d, (29, y + 63), seg, 14, color=MUTED)
        for g, (group, adv) in enumerate(zip(event["groups"], event["advantages"])):
            for j, (c, a) in enumerate(zip(group["candidates"], adv)):
                x = 143 + g * 923 + j * 112
                color = POS if a > 0 else NEG
                tile(im, d, image(c["image"]), x, y, 109, 99, color)
                text(d, (x + 8, y + 101), f"#{j}  {a:+.2f}", 13, color=color)
    save(im, out / "overview" / f"u{lo:03d}-u{hi:03d}.jpg", 86)


def ode_board(reports, start, out):
    im, d = board(1980, 1750, f"固定 ODE  第 {start + 1}–{start + 5} 对",
                  "同 pair、同条件 SHA、同 seed，20 步生成。每格给出姿态、身份、Hands42。")
    for j, (label, _, _) in enumerate(reports):
        text(d, (243 + j * 285, 101), label, 22, bold=True)
    baseline = reports[0][1]["rows"]
    for i in range(5):
        k, y = start + i, 143 + i * 318
        base = baseline[k]
        text(d, (28, y + 37), f"第 {k + 1} 对", 21, bold=True)
        text(d, (28, y + 69), f"seed {base['seed']}", 17, color=MUTED)
        pair = base["pair_id"]
        for n, cut in enumerate((pair[:22], pair[22:])):
            text(d, (28, y + 99 + n * 19), cut, 14, color=MUTED)
        for j, (_, report, _) in enumerate(reports):
            row = report["rows"][k]
            assert (row["pair_id"], row["seed"], row["condition"]["sha256"]) == (
                pair, base["seed"], base["condition"]["sha256"])
            x = 240 + j * 285
            tile(im, d, image(row["image"], verify=True), x, y, 269, 271)
            rw = row["reward"]
            text(d, (x + 3, y + 275),
                 f"姿态 {number(rw.get('pose'))}   ID {number(rw.get('identity'))}   H42 {number(rw.get('hands'))}",
                 14, color=MUTED)
            if row["person_count_error"]:
                text(d, (x + 3, y + 296), f"人数门禁：检测 {row['confident_detections']} 人", 14, color=NEG)
    save(im, out / "ode" / f"pairs-{start + 1:02d}-{start + 5:02d}.jpg", 90)


def regions(candidate):
    return candidate.get("spatial", {}).get("regions", {})


def severe_hands(candidate):
    return {k: v for k, v in regions(candidate).items()
            if k.endswith("_hand") and v.get("pq", {}).get("severity") == "severe"}


def area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def locate_severe(group, candidate):
    plan = group["spatial_target"]
    w, h = plan["candidate_canvas"]["size"]
    for key, region in severe_hands(candidate).items():
        r = region["crop"]
        t = plan["region_plan"]["target_rois"][key]
        intersection = area([max(r[0], t[0]), max(r[1], t[1]), min(r[2], t[2]), min(r[3], t[3])])
        if area(r) <= .15 * w * h and area(r) <= 2 * area(t) and intersection >= .30 * (area(r) + area(t) - intersection):
            return True
    return False


def rerank(event, weights, *, zero_severe=False):
    from src.pose_control.qwen21_full.native_rl.objective import advantages, apply_absolute_costs

    batches = [g["candidates"] for g in event["groups"]]
    scores = []
    for group, candidates in zip(event["groups"], batches):
        scores.append({
            k: [0.0 if zero_severe and k == "spatial_hand" and locate_severe(group, c) else c["reward"][k]
                for c in candidates] for k in candidates[0]["reward"]
        })
    adv, _ = advantages(scores, weights, std_floor=.001, std_floors={"spatial_face": .005, "spatial_hand": .005})
    costs = {"person_count": .10, "identity_swap": .15, "identity_collapse": .15}
    return apply_absolute_costs(adv, {k: [[float(k in c.get("confirmed_cost", ())) for c in group]
                                          for group in batches] for k in costs}, costs, max_abs=3).tolist()


def case_boards(group, event, out):
    cond_path = Path(group["condition"]["path"])
    assert hashlib.sha256(cond_path.read_bytes()).hexdigest() == group["condition"]["sha256"]
    refs = read(cond_path)["images"]
    im, d = board(1400, 400, "U100 第 0 组  条件图", group["pair_id"])
    for j, ref in enumerate(refs):
        x = 30 + j * 342
        tile(im, d, image(ref["file"], verify=True), x, 106, 322, 250)
        text(d, (x + 4, 365), ROLES[ref["role"]], 18, bold=True)
    save(im, out / "case" / "conditions.jpg", 92)

    im, d = board(1400, 855, "U100 第 0 组  八张生成候选",
                  "显示原训练的最终 advantage。红框定位候选 #0 的严重手部区域。")
    for j, (c, a) in enumerate(zip(group["candidates"], event["advantages"][0])):
        x, y = 28 + j % 4 * 341, 105 + j // 4 * 369
        view = image(c["image"], verify=True)
        if j == 0:
            for rb in severe_hands(c).values():
                ImageDraw.Draw(view).rectangle(tuple(rb["crop"]), outline="#FF5048", width=6)
        tile(im, d, view, x, y, 327, 327, POS if a > 0 else NEG)
        text(d, (x + 7, y + 333), f"#{j}    advantage {a:+.3f}", 20, bold=True)
    save(im, out / "case" / "candidates.jpg", 92)

    im, d = board(1400, 650, "U100 第 0 组  人物 0 右手",
                  "每张裁剪来自自己的候选 ROI。不可评估表示该区域在原 SpatialReward 中记零。")
    states = {"severe": "严重", "obvious": "明显", "mild": "轻微", "normal": "正常"}
    for j, c in enumerate(group["candidates"]):
        x, y = 28 + j % 4 * 341, 106 + j // 4 * 265
        rec = regions(c)["0:right_hand"]
        photo = image(c["image"], verify=True).crop(rec["crop"])
        tile(im, d, photo, x, y, 327, 222, NEG if j == 0 else LINE)
        rating = states.get(rec.get("pq", {}).get("severity"), "不可评估")
        text(d, (x + 5, y + 230), f"#{j}    {rating}    局部 {rec['score']:.3f}", 18, bold=True)
    save(im, out / "case" / "right-hands.jpg", 92)
    return refs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--cutoff", required=True)
    args = ap.parse_args()
    run, out = args.run.resolve(), args.out.resolve()
    out.mkdir()
    for folder in ("details", "overview", "rolled-back", "ode", "case"):
        (out / folder).mkdir()
    sys.path.insert(0, str(run.parent / "source-v2"))
    segments = run / "output"
    state = read(run / "pipeline-state.json")
    latest = read(segments / "segment-003" / "update-000130-batch-000130.commit.json")
    assert state["resume_checkpoint"] == latest["checkpoint"]["path"]
    effective, rolled, replays = [], [], []
    for seg, start, retained, total in ARMS:
        for step in range(start, total + 1):
            directory = segments / seg / f"rollout-{step:06d}"
            event, replay = (read(directory / name) for name in ("rollout.json", "replay.json"))
            assert replay["optimizer_updates"] == step and replay["status"] == "updated"
            assert len(event["groups"]) == 2 and all(len(g["candidates"]) == 8 for g in event["groups"])
            item = (step, seg, event, step > retained)
            (rolled if step > retained else effective).append(item)
            if step <= retained:
                replays.append(replay)
    assert len(effective) == latest["counters"]["optimizer_updates"] == 130 and len(rolled) == 10

    run_metadata = read(segments / "segment-003" / "run.json")
    weights, select = run_metadata["weights"], run_metadata["selection_weights"]
    new = {"spatial_face": .30, "spatial_hand": .30, "identity": .15, "hands": .10, "binding": .10, "layout": .05}
    severe = [0, 0, 0, 0]
    changed_top = 0
    chosen = next(event for u, _, event, _ in effective if u == 100)
    old_adv = chosen["advantages"][0]
    only_hand = rerank(chosen, {**weights, "spatial_hand": .30})[0]
    new_adv = rerank(chosen, new)[0]
    guarded_adv = rerank(chosen, new, zero_severe=True)[0]
    for _, _, event, _ in effective:
        orig = rerank(event, weights)
        assert orig == event["advantages"]
        adj = rerank(event, new)
        guarded = rerank(event, new, zero_severe=True)
        for g, a, b, c in zip(event["groups"], orig, adj, guarded):
            changed_top += max(range(8), key=a.__getitem__) != max(range(8), key=b.__getitem__)
            for i, candidate in enumerate(g["candidates"]):
                if severe_hands(candidate):
                    severe[0] += 1
                    severe[1] += a[i] > 0
                    severe[2] += b[i] > 0
                    severe[3] += c[i] > 0
    assert severe == [18, 5, 8, 2] and changed_top == 112

    val = [("初始化", "segment-001", "ode-sft"), ("U025", "segment-001", "ode-000025"),
           ("U050", "segment-001", "ode-000050"), ("U075", "segment-002", "ode-000075"),
           ("U100", "segment-002", "ode-000100"), ("U125", "segment-003", "ode-000125")]
    reports = [(label, read(segments / seg / (name + ".json")), f"output/{seg}/{name}.json") for label, seg, name in val]
    assert all(len(data["rows"]) == 25 for _, data, _ in reports)
    timings = []
    for lo, hi in ((1, 65), (66, 115), (116, 130)):
        times = [(item[2]["rollout_seconds"] + item[2]["reward_seconds"] + replay["replay_seconds"]) / 60
                 for item, replay in zip(effective, replays) if lo <= item[0] <= hi]
        timings.append(round(st.median(times), 2))
    phases = []
    for seg, *_ in (*ARMS, ("segment-004",)):
        log = (run / "logs" / (seg + ".log")).read_text(encoding="utf8")
        utc = next(line.split()[1] for line in log.splitlines() if line.startswith("=== "))
        since = datetime.fromisoformat(utc).astimezone(ZoneInfo("America/New_York")).strftime("%m-%d %H:%M")
        phases.append({"segment": seg, "launch_est": since, "spatial_json_failure": "SpatialReward returned no JSON object" in log})
    case_replay = replays[99]["replay"][0]
    refs = case_boards(chosen["groups"][0], chosen, out)
    result = {
        "cutoff_utc": args.cutoff, "run": str(run), "initialization": run_metadata["initialization"],
        "checkpoint": latest["checkpoint"], "state_phase": state["phase"], "last_segment": state["current_segment"],
        "counts": state["counts"], "effective_updates": len(effective), "rolled_back_updates": len(rolled),
        "actual_weights": weights, "new_weights": new, "severe_and_positives": severe, "changed_top": changed_top,
        "timing_minutes": timings, "phases": phases,
        "ode": [{"label": name, "path": path, "score": sum(select[k] * data["metrics"][k] for k in select),
                 "regressed": data.get("regressed_metrics"), **{k: data["metrics"].get(k) for k in METRICS}}
                for name, data, path in reports],
        "case": {"pair_id": chosen["groups"][0]["pair_id"], "condition": chosen["groups"][0]["condition"],
                 "sde_step": chosen["sde_step"], "refs": refs,
                 "group": chosen["groups"][0], "original": old_adv, "only_hand": only_hand, "new": new_adv,
                 "guarded": guarded_adv, "kl": case_replay["kl"], "grad_norm": case_replay["grad_norm"],
                 "clip_fraction": case_replay["clip_fraction"]},
    }
    (out / "evidence.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("Rendering 140 rollout detail boards, 13 overviews and 5 ODE boards", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks = [pool.submit(review_detail, item, out) for item in effective + rolled]
        tasks += [pool.submit(overview, effective[i:i+10], out) for i in range(0, len(effective), 10)]
        tasks += [pool.submit(ode_board, reports, start, out) for start in range(0, 25, 5)]
        for i, task in enumerate(tasks, 1):
            task.result()
            if i % 25 == 0:
                print(f"{i}/{len(tasks)} boards", flush=True)
    print(f"Verified image count {len(list(out.glob('*/*.jpg')))}", flush=True)


if __name__ == "__main__":
    main()
