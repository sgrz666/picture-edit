#!/usr/bin/env python3
"""Score Qwen-Image-Edit-2511 outputs with the exact SDPose-Wholebody + identity + background
evaluators used in Qwen 2.1 RL eval_40.json, and render side-by-side comparison panels.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def load_font(size: int) -> ImageFont.ImageFont:
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ):
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size)
            except Exception:
                pass
    return ImageFont.load_default()


def fit_tile(img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    im = img.convert("RGB")
    if im.size == (target_w, target_h):
        return im
    ratio = min(target_w / im.width, target_h / im.height)
    nw, nh = max(1, int(round(im.width * ratio))), max(1, int(round(im.height * ratio)))
    resized = im.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (target_w, target_h), (24, 24, 24))
    canvas.paste(resized, ((target_w - nw) // 2, (target_h - nh) // 2))
    return canvas


def fmt_metric(val: float | int | None, prec: int = 3) -> str:
    if val is None:
        return "n/a"
    if isinstance(val, int):
        return str(val)
    return f"{val:.{prec}f}"


def make_panel(
    gid: str,
    tiles: list[tuple[str, Image.Image, str]],
    out_path: Path,
    tile_h: int = 640,
) -> None:
    # Compute uniform tile width from first image aspect ratio
    w0, h0 = tiles[0][1].size
    tile_w = int(round(tile_h * w0 / h0))
    pad = 10
    header_h = 34
    footer_h = 54
    top_banner = 38
    total_w = pad + len(tiles) * (tile_w + pad)
    total_h = top_banner + header_h + tile_h + footer_h + pad

    canvas = Image.new("RGB", (total_w, total_h), (18, 18, 22))
    draw = ImageDraw.Draw(canvas)
    f_title = load_font(20)
    f_hdr = load_font(16)
    f_ft = load_font(13)

    draw.text((pad, 8), f"{gid}  ({w0}x{h0})", fill=(240, 240, 245), font=f_title)
    for idx, (label, img, caption) in enumerate(tiles):
        x = pad + idx * (tile_w + pad)
        y_hdr = top_banner + 6
        draw.text((x + 4, y_hdr), label, fill=(220, 232, 255), font=f_hdr)
        y_img = top_banner + header_h
        canvas.paste(fit_tile(img, tile_w, tile_h), (x, y_img))
        y_ft = y_img + tile_h + 6
        for line_i, line in enumerate(caption.split("\n")):
            draw.text((x + 4, y_ft + line_i * 18), line, fill=(205, 210, 220), font=f_ft)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-json",
        default="/data/shangguanrz/pic-edit-experiments/RL/qwen-edit-2511-dual-baseline-20261219/results.json",
    )
    parser.add_argument(
        "--eval-dir",
        default="/data/shangguanrz/pic-edit-experiments/RL/group-semantic-reward-rl/gpu1-forty-helium-r15-20261219T1030Z/eval-40",
    )
    parser.add_argument(
        "--repo-root",
        default="/home/shangguanrz/project/pic-edit",
    )
    parser.add_argument(
        "--sdpose-python",
        default="/data/shangguanrz/pic-edit-experiments/姿态估计/four-skeleton-compair/.venv/bin/python",
    )
    parser.add_argument(
        "--out-dir",
        default="/data/shangguanrz/pic-edit-experiments/RL/qwen-edit-2511-dual-baseline-20261219/compare",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--skip-scoring", action="store_true")
    args = parser.parse_args()

    repo_root = Path(args.repo_root)
    sys.path.insert(0, str(repo_root))

    results = json.loads(Path(args.results_json).read_text(encoding="utf-8"))
    eval_dir = Path(args.eval_dir)
    eval_data = json.loads((eval_dir / "eval.json").read_text(encoding="utf-8"))
    cfg_path = eval_dir / "config.json"
    out_dir = Path(args.out_dir)
    panels_dir = out_dir / "panels"
    panels_dir.mkdir(parents=True, exist_ok=True)

    ref_groups = {g["group_id"]: g for g in eval_data["groups"]}
    ref_manifests = {Path(m["path"]).parent.name: Path(m["path"]) for m in eval_data["manifests"]}

    scored_2511: dict[str, dict] = {}
    evaluator_info = None

    if not args.skip_scoring:
        from src.pose_control.qwen21_full.native_rl.pose_worker import SDPoseWorker
        from src.pose_control.qwen21_semantic_rl.catalog import (
            group_foreground,
            load_source_canvas,
            load_target_canvas,
        )
        from src.pose_control.qwen21_semantic_rl.config import load_config
        from src.pose_control.qwen21_semantic_rl.correspondence import correspondence, task_prompt
        from src.pose_control.qwen21_semantic_rl.evaluation import _Case, _measure
        from src.pose_control.qwen21_semantic_rl.judge_study import (
            POSE_UPLOAD_CLASS,
            _asset,
            content_class,
            load_study_manifest,
        )
        from src.pose_control.qwen21_semantic_rl.rewards import build_reward_target, load_reward_bank

        print("[Score] Loading config & manifests...", flush=True)
        cfg = load_config(cfg_path)
        group_ids = [row["group_id"] for row in results["groups"]]
        case_by_id = {}
        for gid in group_ids:
            mp = ref_manifests[gid]
            catalog = load_study_manifest(mp, cfg, require_candidates=False)
            root = mp.resolve(strict=True).parent
            matched = [g for g in catalog["groups"] if g["group_id"] == gid]
            assert len(matched) == 1, f"Expected 1 group for {gid} in {mp}, got {len(matched)}"
            group = {**matched[0], "hw": matched[0].get("hw") or catalog["hw"]}
            case_by_id[gid] = _Case(
                group["group_id"],
                group["scene"],
                tuple(group["hw"]),
                task_prompt(group),
                catalog["manifest_sha256"],
                _asset(root, group["source"], "source", content_class(group)),
                _asset(root, group["pose"], "pose", POSE_UPLOAD_CLASS),
                group["target_people"],
                load_target_canvas(group),
                load_source_canvas(group),
                correspondence(group),
                group_foreground(root, group),
            )
        print(f"[Score] Starting SDPose worker ({len(case_by_id)} cases)...", flush=True)

        with SDPoseWorker(Path(args.sdpose_python), device=args.device) as worker:
            bank, evaluator_info = load_reward_bank(cfg.models_root, worker)
            for row in results["groups"]:
                gid = row["group_id"]
                case = case_by_id[gid]
                src_img = Image.open(case.source.path).convert("RGB")
                target = build_reward_target(
                    src_img,
                    case.target_people,
                    bank,
                    hw=case.hw,
                    foreground=case.foreground,
                    person_mapping=case.person_mapping,
                    target_canvas=case.target_canvas,
                    source_canvas=case.source_canvas,
                )
                gen_img = Image.open(row["output_path"]).convert("RGB")
                metrics, references = _measure(gen_img, case, target, bank, cfg)
                scored_2511[gid] = {"metrics": metrics, "reference_regions": references}
                print(
                    f"[Scored] {gid}: OKS={fmt_metric(metrics['pose_oks'])} "
                    f"ID={fmt_metric(metrics['identity_cosine'])} "
                    f"BG={fmt_metric(metrics['background'])} "
                    f"HandP={fmt_metric(metrics['hands_placement'])} "
                    f"HandG={fmt_metric(metrics['hands_gesture'])} "
                    f"Cnt={metrics['person_count']} (det={metrics['pose_detections']}/{metrics['raw_detections']})",
                    flush=True,
                )

    # Summarize comparison against Step 11, Step 13 (parent), Step 16 (u16)
    metric_keys = [
        "pose_oks",
        "identity_cosine",
        "background",
        "hands_placement",
        "hands_gesture",
        "worst_endpoint",
        "person_count",
    ]
    arm_metrics: dict[str, dict[str, list[float]]] = {
        a: {k: [] for k in metric_keys} for a in ("step11", "parent", "u16", "qwen_edit_2511")
    }
    per_group = []
    for row in results["groups"]:
        gid = row["group_id"]
        rg = ref_groups[gid]
        src_img = Image.open(row["source_path"]).convert("RGB")
        pose_img = Image.open(row["pose_path"]).convert("RGB")
        img_s11 = Image.open(eval_dir / rg["arms"]["step11"]["image"]["path"]).convert("RGB")
        img_s13 = Image.open(eval_dir / rg["arms"]["parent"]["image"]["path"]).convert("RGB")
        img_s16 = Image.open(eval_dir / rg["arms"]["u16"]["image"]["path"]).convert("RGB")
        img_2511 = Image.open(row["output_path"]).convert("RGB")

        m_s11 = rg["arms"]["step11"]["metrics"]
        m_s13 = rg["arms"]["parent"]["metrics"]
        m_s16 = rg["arms"]["u16"]["metrics"]
        m_2511 = scored_2511.get(gid, {}).get("metrics")

        for arm_name, m in (("step11", m_s11), ("parent", m_s13), ("u16", m_s16), ("qwen_edit_2511", m_2511)):
            if m is None:
                continue
            for k in metric_keys:
                v = m.get(k)
                if v is not None:
                    arm_metrics[arm_name][k].append(float(v))

        def cap(m: dict | None, extra: str = "") -> str:
            if m is None:
                return extra
            return (
                f"OKS:{fmt_metric(m.get('pose_oks'))} ID:{fmt_metric(m.get('identity_cosine'))} BG:{fmt_metric(m.get('background'))}\n"
                f"HPos:{fmt_metric(m.get('hands_placement'))} HGes:{fmt_metric(m.get('hands_gesture'))} Cnt:{fmt_metric(m.get('person_count'), 1)}"
            )

        tiles = [
            ("Source A", src_img, f"input\n{src_img.size[0]}x{src_img.size[1]}"),
            ("Target Pose (SDPose)", pose_img, f"condition\n{pose_img.size[0]}x{pose_img.size[1]}"),
            ("Qwen2.1 RL Step11", img_s11, cap(m_s11)),
            ("Qwen2.1 RL Step13", img_s13, cap(m_s13)),
            ("Qwen2.1 RL Step16", img_s16, cap(m_s16)),
            ("Qwen-Edit-2511 Base", img_2511, cap(m_2511, f"CFG={results['true_cfg_scale']} steps={results['steps']}")),
        ]
        panel_path = panels_dir / f"{gid}_compare.png"
        make_panel(gid, tiles, panel_path, tile_h=640)
        per_group.append({
            "group_id": gid,
            "hw": row["hw"],
            "panel_path": str(panel_path),
            "qwen_edit_2511": m_2511,
            "step11": m_s11,
            "parent_step13": m_s13,
            "u16_step16": m_s16,
            "elapsed_sec": row.get("elapsed_sec"),
        })

    # Stack overview grid
    panel_imgs = [Image.open(r["panel_path"]).convert("RGB") for r in per_group]
    if panel_imgs:
        grid_w = max(im.width for im in panel_imgs)
        grid_h = sum(im.height for im in panel_imgs) + 12 * (len(panel_imgs) - 1)
        grid = Image.new("RGB", (grid_w, grid_h), (12, 12, 16))
        y = 0
        for im in panel_imgs:
            grid.paste(im, (0, y))
            y += im.height + 12
        grid_path = out_dir / "overview_grid.jpg"
        grid.save(grid_path, quality=92)
        print(f"Saved overview grid: {grid_path} ({grid.size})", flush=True)

    summary = {}
    for arm_name, buckets in arm_metrics.items():
        summary[arm_name] = {
            k: {
                "mean": statistics.fmean(vals) if vals else None,
                "n": len(vals),
            }
            for k, vals in buckets.items()
        }

    report = {
        "schema": "qwen_edit_2511_vs_qwen21_rl_compare_v1",
        "pose_backend": "sdpose",
        "evaluator": evaluator_info,
        "model_2511_meta": {k: v for k, v in results.items() if k != "groups"},
        "ref_eval_dir": str(eval_dir),
        "summary": summary,
        "groups": per_group,
    }
    report_path = out_dir / "comparison_summary.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved summary: {report_path}", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
