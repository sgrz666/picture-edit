#!/usr/bin/env python3
"""Stage 3: Prepare arm eval dirs, aggregate all 8 arms (2 baselines + Track A/B x 3), and build visual boards."""
from __future__ import annotations

import argparse
import json
import os
import statistics
from pathlib import Path

from PIL import Image, ImageDraw

BASE_EVAL_DIR = Path(
    "/data/shangguanrz/pic-edit-experiments/one/native-v911-single-faceid-xhs-10k/final_test_eval_step7000"
)
BASE_DATA_DIR = Path(
    "/data/shangguanrz/pic-edit-experiments/one/native-v911-single-faceid-xhs-10k/data"
)
DEFAULT_OUT_DIR = Path(
    "/data/shangguanrz/pic-edit-experiments/one/native-v911-single-faceid-kandinsky-sr-ablation-20261208"
)

NEW_ARMS = [
    "trackA_bicubic_off",
    "trackA_bicubic_adapter_orig",
    "trackA_sr_off",
    "trackA_sr_adapter_orig",
    "trackA_sr_adapter_sr",
    "trackB_sr_off",
    "trackB_sr_adapter_orig",
    "trackB_sr_adapter_sr",
]


def remap_path(path_str: str) -> str:
    return path_str.replace("/xiaohongshu(single)/", "/xiaohongshu(single-rl)/")


def stage_prepare(out_dir: Path) -> None:
    test_rows = [
        json.loads(l) for l in (BASE_DATA_DIR / "test_64.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    eval_root = out_dir / "eval_arms"
    eval_root.mkdir(parents=True, exist_ok=True)
    off_src = BASE_EVAL_DIR / "images_faceid_off"

    for arm in NEW_ARMS:
        img_dir = out_dir / f"images_{arm}"
        missing = [r["pair_id"] for r in test_rows if not (img_dir / f"{r['pair_id']}.png").is_file()]
        if missing:
            raise RuntimeError(f"Arm {arm} missing {len(missing)} images, e.g. {missing[:5]}")
        adir = eval_root / arm
        adir.mkdir(parents=True, exist_ok=True)
        for link_name, target in [
            ("images_faceid_on", img_dir),
            ("images_faceid_off", off_src),
            ("data", BASE_DATA_DIR),
        ]:
            lp = adir / link_name
            if lp.is_symlink() or lp.exists():
                lp.unlink()
            os.symlink(str(target), str(lp))
        manifest = {
            "arm": arm,
            "total_test_pairs": len(test_rows),
            "on_records": [{"pair_id": r["pair_id"], "path": str(img_dir / f"{r['pair_id']}.png")} for r in test_rows],
            "off_records": [{"pair_id": r["pair_id"], "path": str(off_src / f"{r['pair_id']}.png")} for r in test_rows],
        }
        (adir / "generation_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"[prepare] {arm}: 64/64 ready -> {adir}", flush=True)


def stage_summarize(out_dir: Path) -> None:
    base_fm = json.loads((BASE_EVAL_DIR / "face_metrics.json").read_text(encoding="utf-8"))
    base_sp = json.loads((BASE_EVAL_DIR / "sdpose_metrics.json").read_text(encoding="utf-8"))
    sr_manifest = json.loads((out_dir / "sr_manifest.json").read_text(encoding="utf-8"))
    test_rows = [
        json.loads(l) for l in (BASE_DATA_DIR / "test_64.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    pair_face_side = {}
    for r in test_rows:
        fid = Path(r["faceid_cache"]["path"]).stem
        bx = sr_manifest["frames"][fid]["detected_box_xyxy"]
        pair_face_side[r["pair_id"]] = max(bx[2] - bx[0], bx[3] - bx[1])

    off_f = {r["pair_id"]: r for r in base_fm["per_pair_off"]}
    off_s = {r["pair_id"]: r for r in base_sp["per_pair_off"]}
    pids = sorted(off_f.keys())

    arms_data = {
        "baseline_off": (off_f, off_s, BASE_EVAL_DIR / "images_faceid_off"),
        "baseline_on": (
            {r["pair_id"]: r for r in base_fm["per_pair_on"]},
            {r["pair_id"]: r for r in base_sp["per_pair_on"]},
            BASE_EVAL_DIR / "images_faceid_on",
        ),
    }
    for arm in NEW_ARMS:
        adir = out_dir / "eval_arms" / arm
        fm = json.loads((adir / "face_metrics.json").read_text(encoding="utf-8"))
        sp = json.loads((adir / "sdpose_metrics.json").read_text(encoding="utf-8"))
        arms_data[arm] = (
            {r["pair_id"]: r for r in fm["per_pair_on"]},
            {r["pair_id"]: r for r in sp["per_pair_on"]},
            out_dir / f"images_{arm}",
        )

    def _mean(vals):
        v = [x for x in vals if x is not None]
        return round(statistics.mean(v), 4) if v else None

    summary_table = {}
    stratified = {}
    for arm, (af, as_, _) in arms_data.items():
        dg = [af[p]["glint_source_cos"] - off_f[p]["glint_source_cos"] for p in pids]
        dw = [af[p]["w600k_source_cos"] - off_f[p]["w600k_source_cos"] for p in pids]
        summary_table[arm] = {
            "glint_cos": _mean([af[p]["glint_source_cos"] for p in pids]),
            "d_glint_vs_off": _mean(dg),
            "med_d_glint": round(statistics.median(dg), 4),
            "glint_win_vs_off": sum(1 for x in dg if x > 0),
            "w600k_cos": _mean([af[p]["w600k_source_cos"] for p in pids]),
            "d_w600k_vs_off": _mean(dw),
            "med_d_w600k": round(statistics.median(dw), 4),
            "w600k_win_vs_off": sum(1 for x in dw if x > 0),
            "face_det_rate": _mean([1.0 if af[p]["gen_face_detected"] else 0.0 for p in pids]),
            "face_sharpness": round(statistics.mean([af[p]["face_sharpness_lapvar"] for p in pids if af[p]["face_sharpness_lapvar"] is not None]), 2),
            "gt_lmk5_nme": _mean([af[p]["gt_face_lmk5_nme_diag"] for p in pids]),
            "body_pck_010": _mean([as_[p]["body_pck_010"] for p in pids]),
            "hand_det_rate": _mean([as_[p]["hand_det_rate"] for p in pids]),
            "hand_pck_020": _mean([as_[p]["hand_pck_020"] for p in pids]),
            "bg_l1_vs_gt": round(statistics.mean([af[p]["bg_l1_vs_gt"] for p in pids if af[p]["bg_l1_vs_gt"] is not None]), 3),
            "bg_l1_vs_src": round(statistics.mean([af[p]["bg_l1_vs_src"] for p in pids if af[p]["bg_l1_vs_src"] is not None]), 3),
        }
        # Stratified metrics
        bins = {
            "off_lt_020": [p for p in pids if off_f[p]["glint_source_cos"] < 0.20],
            "off_020_040": [p for p in pids if 0.20 <= off_f[p]["glint_source_cos"] < 0.40],
            "off_ge_040": [p for p in pids if off_f[p]["glint_source_cos"] >= 0.40],
            "face_small_lt150": [p for p in pids if pair_face_side[p] < 150.0],
            "face_med_150_210": [p for p in pids if 150.0 <= pair_face_side[p] < 210.0],
            "face_large_ge210": [p for p in pids if pair_face_side[p] >= 210.0],
            "excl_69e1f95c": [p for p in pids if not p.endswith("_69e1f95c")],
            "only_69e1f95c": [p for p in pids if p.endswith("_69e1f95c")],
        }
        stratified[arm] = {
            bname: {
                "n": len(sub),
                "glint": _mean([af[p]["glint_source_cos"] for p in sub]),
                "d_glint": _mean([af[p]["glint_source_cos"] - off_f[p]["glint_source_cos"] for p in sub]),
                "w600k": _mean([af[p]["w600k_source_cos"] for p in sub]),
                "d_w600k": _mean([af[p]["w600k_source_cos"] - off_f[p]["w600k_source_cos"] for p in sub]),
            }
            for bname, sub in bins.items()
        }

    out = {"summary": summary_table, "stratified": stratified}
    (out_dir / "all_arms_comparison.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("=== ALL 8 ARMS SUMMARY (test_64, N=64 paired) ===")
    hdr = f"{'Arm':24s} | {'Glint':>6s} ({'dGlint':>7s}, {'win':>3s}) | {'w600k':>6s} ({'dw600k':>7s}, {'win':>3s}) | {'Sharp':>6s} | {'NME':>6s} | {'Body17':>6s} | {'Hand42':>6s} | {'bgGT':>6s} | {'bgSrc':>6s}"
    print(hdr)
    print("-" * len(hdr))
    for arm, s in summary_table.items():
        print(
            f"{arm:24s} | {s['glint_cos']:6.4f} ({s['d_glint_vs_off']:+7.4f}, {s['glint_win_vs_off']:2d} ) | "
            f"{s['w600k_cos']:6.4f} ({s['d_w600k_vs_off']:+7.4f}, {s['w600k_win_vs_off']:2d} ) | "
            f"{s['face_sharpness']:6.2f} | {s['gt_lmk5_nme']:6.4f} | {s['body_pck_010']:6.4f} | "
            f"{s['hand_pck_020']:6.4f} | {s['bg_l1_vs_gt']:6.2f} | {s['bg_l1_vs_src']:6.2f}"
        )


def stage_boards(out_dir: Path) -> None:
    from src.data.canvas_contract import CanvasSpec

    sr_manifest = json.loads((out_dir / "sr_manifest.json").read_text(encoding="utf-8"))
    base_fm = json.loads((BASE_EVAL_DIR / "face_metrics.json").read_text(encoding="utf-8"))
    off_f = {r["pair_id"]: r for r in base_fm["per_pair_off"]}
    on_f = {r["pair_id"]: r for r in base_fm["per_pair_on"]}
    arm_fms = {
        arm: {r["pair_id"]: r for r in json.loads((out_dir / "eval_arms" / arm / "face_metrics.json").read_text(encoding="utf-8"))["per_pair_on"]}
        for arm in NEW_ARMS
    }
    test_rows = {
        r["pair_id"]: r
        for r in [json.loads(l) for l in (BASE_DATA_DIR / "test_64.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    }

    # 8 diagnostic sentinel pairs covering:
    # - 2 hard small/occluded 69e1f95c pairs, 1 large clean 3/4 turn (pair_123),
    # - 1 hand-cheek occlusion (pair_1224), 1 bg-drift outlier (pair_1084),
    # - 1 clean localized ID drift (pair_1299), 2 clear gain pairs (pair_537, pair_780)
    sentinels = [
        "pair_857_69e1f95c",
        "pair_325_69e1f95c",
        "pair_123_69cf2df4",
        "pair_1224_6a8c1c0f",
        "pair_1084_692567f3",
        "pair_1299_69f9bcc4",
        "pair_537_692d588c",
        "pair_780_69a1723f",
    ]
    sentinels = [p for p in sentinels if p in test_rows]

    boards_dir = out_dir / "visual_boards"
    boards_dir.mkdir(exist_ok=True)

    def build_board(track_label: str, arms3: list[str], out_path: Path):
        col_w, col_h = 240, 320
        header_h = 34
        row_h = col_h + header_h
        cols = ["Source", "SR Face", "Target GT", "Base OFF", "Base ON", arms3[0], arms3[1], arms3[2]]
        W = col_w * len(cols)
        title_h = 42
        canvas = Image.new("RGB", (W, title_h + row_h * len(sentinels)), (16, 16, 20))
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 12), f"{track_label}  |  Cols: " + " | ".join(cols), fill=(255, 255, 255))

        for r_idx, pid in enumerate(sentinels):
            row = test_rows[pid]
            frame_id = Path(row["faceid_cache"]["path"]).stem
            cond = json.loads(Path(row["qwen_condition"]["path"]).read_text(encoding="utf-8"))
            v4_row = json.loads(Path(row["v4_manifest"]["path"]).read_text(encoding="utf-8").splitlines()[0])
            src_canvas = CanvasSpec.from_record(cond["images"][0]["canvas"])
            tgt_canvas = CanvasSpec.from_record(cond["images"][1]["canvas"])

            with Image.open(remap_path(v4_row["source_rgb"]["path"])) as im:
                im_src = src_canvas.image(im.convert("RGB"), fill=(128, 128, 128)).resize((col_w, col_h), Image.Resampling.LANCZOS)
            with Image.open(sr_manifest["frames"][frame_id]["files"]["sr_face_ref256"]["path"]) as im:
                im_sr = im.convert("RGB").resize((col_w, col_w), Image.Resampling.LANCZOS)
                pad_sr = Image.new("RGB", (col_w, col_h), (40, 40, 44))
                pad_sr.paste(im_sr, (0, (col_h - col_w) // 2))
            with Image.open(remap_path(v4_row["target_rgb"]["path"])) as im:
                im_gt = tgt_canvas.image(im.convert("RGB"), fill=(128, 128, 128)).resize((col_w, col_h), Image.Resampling.LANCZOS)

            def load_gen(p: Path):
                with Image.open(p) as im:
                    return im.convert("RGB").resize((col_w, col_h), Image.Resampling.LANCZOS)

            imgs = [
                im_src,
                pad_sr,
                im_gt,
                load_gen(BASE_EVAL_DIR / "images_faceid_off" / f"{pid}.png"),
                load_gen(BASE_EVAL_DIR / "images_faceid_on" / f"{pid}.png"),
                load_gen(out_dir / f"images_{arms3[0]}" / f"{pid}.png"),
                load_gen(out_dir / f"images_{arms3[1]}" / f"{pid}.png"),
                load_gen(out_dir / f"images_{arms3[2]}" / f"{pid}.png"),
            ]
            y0 = title_h + r_idx * row_h
            g_off = off_f[pid]["glint_source_cos"]
            g_on = on_f[pid]["glint_source_cos"]
            g_a = [arm_fms[a][pid]["glint_source_cos"] for a in arms3]
            w_a = [arm_fms[a][pid]["w600k_source_cos"] for a in arms3]
            hdr_txt = (
                f"{pid} | Glint: OFF={g_off:.3f} ON={g_on:.3f} | "
                f"{arms3[0]}={g_a[0]:.3f}(w={w_a[0]:.3f}) | "
                f"{arms3[1]}={g_a[1]:.3f}(w={w_a[1]:.3f}) | "
                f"{arms3[2]}={g_a[2]:.3f}(w={w_a[2]:.3f})"
            )
            draw.rectangle([0, y0, W, y0 + header_h], fill=(28, 28, 34))
            draw.text((10, y0 + 9), hdr_txt, fill=(255, 232, 160))
            for c_idx, im in enumerate(imgs):
                canvas.paste(im, (c_idx * col_w, y0 + header_h))

        canvas.save(out_path, quality=90)
        print(f"[boards] saved {out_path} ({canvas.width}x{canvas.height})", flush=True)

    build_board("TRACK A (3-Ref: Source + SR Face + Pose)", ["trackA_sr_off", "trackA_sr_adapter_orig", "trackA_sr_adapter_sr"], boards_dir / "board_trackA_8sentinels.jpg")
    build_board("TRACK B (2-Ref: SR-PasteBack + Pose)", ["trackB_sr_off", "trackB_sr_adapter_orig", "trackB_sr_adapter_sr"], boards_dir / "board_trackB_8sentinels.jpg")

    # Direct Bicubic vs Kandinsky SR 3-ref comparison board (8 columns)
    if (out_dir / "images_trackA_bicubic_off").is_dir() and (out_dir / "images_trackA_bicubic_adapter_orig").is_dir():
        col_w, col_h = 240, 320
        header_h = 34
        row_h = col_h + header_h
        cols = ["Source", "Bicubic 256", "SR x2_c0 256", "Base OFF", "A2-Bicubic", "A2-SR", "A3-Bicubic+ID", "A3-SR+ID"]
        W = col_w * len(cols)
        title_h = 42
        canvas = Image.new("RGB", (W, title_h + row_h * len(sentinels)), (16, 16, 20))
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 12), "BICUBIC vs KANDINSKY SR (Track A 3-Ref)  |  Cols: " + " | ".join(cols), fill=(255, 255, 255))
        for r_idx, pid in enumerate(sentinels):
            row = test_rows[pid]
            frame_id = Path(row["faceid_cache"]["path"]).stem
            cond = json.loads(Path(row["qwen_condition"]["path"]).read_text(encoding="utf-8"))
            v4_row = json.loads(Path(row["v4_manifest"]["path"]).read_text(encoding="utf-8").splitlines()[0])
            src_canvas = CanvasSpec.from_record(cond["images"][0]["canvas"])
            with Image.open(remap_path(v4_row["source_rgb"]["path"])) as im:
                im_src = src_canvas.image(im.convert("RGB"), fill=(128, 128, 128)).resize((col_w, col_h), Image.Resampling.LANCZOS)

            def pad_sq(p: Path):
                with Image.open(p) as im:
                    sq = im.convert("RGB").resize((col_w, col_w), Image.Resampling.LANCZOS)
                c = Image.new("RGB", (col_w, col_h), (40, 40, 44))
                c.paste(sq, (0, (col_h - col_w) // 2))
                return c

            def load_g(p: Path):
                with Image.open(p) as im:
                    return im.convert("RGB").resize((col_w, col_h), Image.Resampling.LANCZOS)

            sr_p = Path(sr_manifest["frames"][frame_id]["files"]["sr_face_ref256"]["path"])
            bic_p = sr_p.parent / "orig_face_ref256_bicubic.png"
            imgs = [
                im_src,
                pad_sq(bic_p),
                pad_sq(sr_p),
                load_g(BASE_EVAL_DIR / "images_faceid_off" / f"{pid}.png"),
                load_g(out_dir / "images_trackA_bicubic_off" / f"{pid}.png"),
                load_g(out_dir / "images_trackA_sr_off" / f"{pid}.png"),
                load_g(out_dir / "images_trackA_bicubic_adapter_orig" / f"{pid}.png"),
                load_g(out_dir / "images_trackA_sr_adapter_orig" / f"{pid}.png"),
            ]
            y0 = title_h + r_idx * row_h
            hdr_txt = (
                f"{pid} | Glint: BaseOFF={off_f[pid]['glint_source_cos']:.3f} | "
                f"A2-Bic={arm_fms['trackA_bicubic_off'][pid]['glint_source_cos']:.3f} vs A2-SR={arm_fms['trackA_sr_off'][pid]['glint_source_cos']:.3f} | "
                f"A3-Bic={arm_fms['trackA_bicubic_adapter_orig'][pid]['glint_source_cos']:.3f} vs A3-SR={arm_fms['trackA_sr_adapter_orig'][pid]['glint_source_cos']:.3f}"
            )
            draw.rectangle([0, y0, W, y0 + header_h], fill=(28, 28, 34))
            draw.text((10, y0 + 9), hdr_txt, fill=(255, 232, 160))
            for c_idx, im in enumerate(imgs):
                canvas.paste(im, (c_idx * col_w, y0 + header_h))
        out_p = boards_dir / "board_bicubic_vs_sr_8sentinels.jpg"
        canvas.save(out_p, quality=90)
        print(f"[boards] saved {out_p} ({canvas.width}x{canvas.height})", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--stage", choices=["prepare", "summarize", "boards"], required=True)
    args = ap.parse_args()
    if args.stage == "prepare":
        stage_prepare(args.out_dir)
    elif args.stage == "summarize":
        stage_summarize(args.out_dir)
    elif args.stage == "boards":
        stage_boards(args.out_dir)


if __name__ == "__main__":
    main()
