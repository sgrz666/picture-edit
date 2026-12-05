#!/usr/bin/env python3
"""HIA 规模化全量自动筛选与配对流水线编排器 (全量 25,000 视频支持).

串联四大阶段:
  Stage 1 (extract):    流式多线程解码 + ONNX/CUDA 推理 (YOLOX+DWPose+SCRFD) + MediaPipe 21 点手部去重影质检门禁 -> 提取合格帧并落盘
  Stage 2 (dedup):      基于 64-bit DCT pHash64 倒排索引 + 原图 RGB 校验的跨视频近重复聚类审计
  Stage 3 (finalize):   按视频互斥划分 (Train/Val/Test 80/10/10) + 有界动作配对 (Pairs) + 双手清晰严格子集 (Strict) 导出
  Stage 4 (verify):     全量 SHA256 哈希复核 + 姿态/掩码契约复核 (零容忍校验)

特性:
  1. 断点自动续跑: 依赖 records/<clip_id>.json 缓存机制，中断后重新运行秒级跳过已完成视频
  2. 显存与内存安全: Linux memfd 内存解码，按视频处理不产生临时 MP4 垃圾
  3. 磁盘空间安全拦截: 启动前检查目标磁盘剩余空间 (全量至少需 80GB)
  4. 支持分片批处理 (--shards 000,001 或 --all) 与调试干跑 (--limit-videos / --dry-run)
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

SCRIPT_DIR = Path(__file__).resolve().parent
EXP_DIR = SCRIPT_DIR.parent
SOURCE_DIR = EXP_DIR / "source"
CONFIG_DIR = EXP_DIR / "configs"

sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SOURCE_DIR))

from hia_source import inventory, stratified_sample
from v2_duplicates import find_duplicate_links
from v2_finalize import finalize_v2, verify_v2
import v2_pipeline


def _format_bytes(size: int | float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(size) < 1024.0 or unit == "TB":
            return f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{size:.2f} TB"


def _check_disk_space(path: Path, min_gb: float = 80.0) -> None:
    path.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(path)
    free_gb = usage.free / (1024 ** 3)
    print(f"[*] 目标盘磁盘空间: 总计 {_format_bytes(usage.total)}, 已用 {_format_bytes(usage.used)}, 剩余 {free_gb:.1f} GB")
    if free_gb < min_gb:
        raise RuntimeError(
            f"目标路径 {path} 可用空间仅剩 {free_gb:.1f} GB，低于全量处理建议阈值 {min_gb:.1f} GB! "
            f"请检查挂载点是否为 /data 数据盘。"
        )


def _load_json(path: Path | str) -> dict:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def _dump_json(path: Path | str, value: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.parent / f".tmp_{p.name}_{time.time_ns()}"
    with temp.open("w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
    temp.replace(p)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="HIA 25,000 规模化全自动筛选与动作配对流水线",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # 路径配置
    parser.add_argument(
        "--raw",
        default="/data/shangguanrz/pic-edit-datasets/HIA-RAW",
        help="HIA-RAW 原始数据集根目录 (包含 videos/*.zip)",
    )
    parser.add_argument(
        "--out-dir",
        default="/data/shangguanrz/pic-edit-datasets/HIA_processed_v2_full_20261027",
        help="处理产物根输出目录 (默认落 /data 盘)",
    )
    parser.add_argument(
        "--gate-config",
        default=str(CONFIG_DIR / "hia_v2_anti_ghosting_v1.json"),
        help="手部抗重影与清晰度门禁配置文件",
    )
    parser.add_argument(
        "--audit-config",
        default=str(CONFIG_DIR / "quality_gate_audit_v2.json"),
        help="分层质量审核批准文件 (16 批准层级)",
    )
    parser.add_argument(
        "--hand-model",
        default="/data/shangguanrz/pic-edit-runtime/hia_v2_20261026/hand_landmarker.task",
        help="MediaPipe HandLandmarker 模型权重文件",
    )
    parser.add_argument(
        "--gate-id",
        default="hia_visible_v2_antighost_2",
        help="质量门禁标识符",
    )

    # 抽样与分片控制
    parser.add_argument(
        "--shards",
        default="all",
        help="要处理的 ZIP 分片编号，逗号隔开 (如 '000,001') 或 'all' 代表全部 25 分片",
    )
    parser.add_argument(
        "--per-shard",
        type=int,
        default=1000,
        help="每个分片处理的视频数 (1000 即包含该分片全部视频)",
    )
    parser.add_argument(
        "--limit-videos",
        type=int,
        default=None,
        help="全局最大处理视频数 (用于小规模试跑/冒烟测试，如 50)",
    )
    parser.add_argument(
        "--sample-fps",
        type=float,
        default=4.0,
        help="抽帧评估帧率 (FPS)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=36,
        help="每个视频评估的最大帧数 (0 代表不限)",
    )

    # 性能与硬件
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="CPU 质量评估多线程工作进程数",
    )
    parser.add_argument(
        "--queue-size",
        type=int,
        default=16,
        help="流水线缓冲队列深度",
    )

    # 阶段与校验控制
    parser.add_argument(
        "--stage",
        choices=["all", "extract", "dedup", "finalize", "verify"],
        default="all",
        help="执行指定流水线阶段或全部串联执行",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20261026,
        help="视频抽样与数据集划分随机种子",
    )
    parser.add_argument(
        "--check-hashes",
        action="store_true",
        default=True,
        help="最终验证阶段是否逐图复核真实文件 SHA256",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只读取清点原始数据并输出规划报告，不启动实际提取",
    )

    return parser.parse_args()


def stage_extract(args: argparse.Namespace, pool_dir: Path) -> dict:
    """Stage 1: 内存流式解码 + 模型推理 + 频域抗重影门禁提取合格帧"""
    print("\n" + "=" * 70)
    print(">>> [Stage 1/4] 启动视频流式解码、模型推理与质量质检...")
    print(f"    原始数据: {args.raw}")
    print(f"    落盘池:   {pool_dir}")
    print(f"    门禁规则: {args.gate_id}")
    print("=" * 70)

    # 构建并解析选定视频清单
    all_sources = inventory(args.raw)
    total_raw_videos = len(all_sources)

    # 分片过滤
    if args.shards != "all":
        target_shards = set(args.shards.split(","))
        sources = [row for row in all_sources if row["shard"] in target_shards]
    else:
        sources = all_sources

    # 样本数量
    if args.per_shard < 1000:
        sources = stratified_sample(sources, args.per_shard, seed=args.seed)

    if args.limit_videos:
        sources = sources[:args.limit_videos]

    print(f"[*] 清点完成: HIA-RAW 总视频数: {total_raw_videos}, 本轮待处理视频数: {len(sources)}")

    if args.dry_run:
        print("[!] Dry-run 模式：跳过实际提取阶段。")
        return {"dry_run": True, "planned_videos": len(sources)}

    # 调用 v2_pipeline
    pipeline_args = argparse.Namespace(
        raw=args.raw,
        out=str(pool_dir),
        hand_model=args.hand_model,
        config=args.gate_config,
        gate_id=args.gate_id,
        sample_fps=args.sample_fps,
        max_frames=args.max_frames,
        per_shard=args.per_shard,
        clips_file=None,
        limit_videos=args.limit_videos,
        workers=args.workers,
        queue_size=args.queue_size,
        seed=args.seed,
        calibration=False,
    )

    t0 = time.monotonic()
    v2_pipeline.run(pipeline_args)
    elapsed = time.monotonic() - t0

    # 统计 records 成果
    records_dir = pool_dir / "records"
    records = list(records_dir.glob("*.json"))
    total_saved_frames = len(list((pool_dir / "images").glob("*/*.png")))

    print(f"\n[OK] [Stage 1 完成] 耗时: {elapsed:.1f} 秒 (~{elapsed/60:.1f} 分钟)")
    print(f"    处理视频 records: {len(records)} 个")
    print(f"    质检合格落盘帧:   {total_saved_frames} 帧")

    return {
        "elapsed_sec": elapsed,
        "processed_records": len(records),
        "saved_frames": total_saved_frames,
    }


def stage_dedup(pool_dir: Path, prov_dir: Path) -> dict:
    """Stage 2: 跨视频 pHash64 倒排索引近重复检测与聚合"""
    print("\n" + "=" * 70)
    print(">>> [Stage 2/4] 启动跨视频近重复聚类与防泄漏审计 (pHash64)...")
    print("=" * 70)

    t0 = time.monotonic()
    dedup_audit = find_duplicate_links(str(pool_dir))
    elapsed = time.monotonic() - t0

    dedup_path = prov_dir / "duplicate_audit.json"
    _dump_json(dedup_path, dedup_audit)

    links = dedup_audit.get("links", [])
    stats = dedup_audit.get("stats", {})

    print(f"[OK] [Stage 2 完成] 耗时: {elapsed:.1f} 秒")
    print(f"    索引帧数:         {stats.get('frames_indexed', 0)}")
    print(f"    发现重复/关联对数: {len(links)} 组 (已保存至 {dedup_path})")

    return dedup_audit


def stage_finalize(
    pool_dir: Path,
    release_dir: Path,
    audit_config_path: str,
    duplicate_links: list,
    seed: int,
) -> dict:
    """Stage 3: 视频互斥切分 (Train/Val/Test) + 有界动作配对 (Pairs) 导出"""
    print("\n" + "=" * 70)
    print(">>> [Stage 3/4] 启动视频级划分与动作对配对构建 (finalize_v2)...")
    print("=" * 70)

    if release_dir.exists():
        # 如果已经存在旧目录，备份并提示
        backup_name = f"release_backup_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
        backup_dir = release_dir.parent / backup_name
        print(f"[!] 检测到已存在 release 目录，自动重命名备份至: {backup_dir}")
        release_dir.rename(backup_dir)

    t0 = time.monotonic()
    summary = finalize_v2(
        records_root=str(pool_dir),
        out_root=str(release_dir),
        quality_gate_audit=audit_config_path,
        seed=seed,
        ratios=(0.8, 0.1, 0.1),
        duplicate_links=duplicate_links,
        max_sources_per_target=4,
        source_candidate_budget=32,
        min_time_gap_sec=0.25,
        min_pose_distance=0.06,
        min_hand_distance=0.10,
        min_face_distance=0.06,
        confidence_threshold=0.3,
        defer_unapproved_strata=False,
    )
    elapsed = time.monotonic() - t0

    print(f"[OK] [Stage 3 完成] 耗时: {elapsed:.1f} 秒")
    print("    【主集 (Main Pass) 规模】:")
    for split, data in summary.get("splits", {}).items():
        print(f"      - {split:<5}: {data['frames']:>6} 帧, {data['pairs']:>6} 对")
    print("    【严格双手可见 (Strict) 规模】:")
    for split, data in summary.get("strict_splits", {}).items():
        print(f"      - {split:<5}: {data['frames']:>6} 帧, {data['pairs']:>6} 对")

    return summary


def stage_verify(release_dir: Path, prov_dir: Path, check_hashes: bool) -> dict:
    """Stage 4: 零容忍数据集一致性与真实哈希复核"""
    print("\n" + "=" * 70)
    print(f">>> [Stage 4/4] 启动数据集契约与真实哈希复核 (verify_v2, check_hashes={check_hashes})...")
    print("=" * 70)

    t0 = time.monotonic()
    res = verify_v2(str(release_dir), check_hashes=check_hashes)
    elapsed = time.monotonic() - t0

    report_path = prov_dir / "release_verification.json"
    _dump_json(report_path, res)

    if not res.get("passed", False):
        print(f"[X] 验证未通过! 错误清单: {res.get('errors')}")
        raise RuntimeError("数据集验证失败，请根据错误信息排查。")

    print(f"[OK] [Stage 4 完成] 耗时: {elapsed:.1f} 秒 (验证结果已记录至 {report_path})")
    print("    >>> 契约、哈希、几何遮挡掩码、动作距离全部 100% 验证通过 (Zero Error) <<<")

    return res


def main():
    args = parse_args()
    t_start = time.monotonic()

    out_root = Path(args.out_dir).resolve()
    pool_dir = out_root / "dense_pool"
    release_dir = out_root / "release"
    prov_dir = out_root / "provenance"

    prov_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("      HIA 规模化脸手数据集全量自动构建系统 (V2 Pipeline Orchestrator)")
    print("=" * 70)
    print(f"  当前时间:       {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  原始数据集:     {args.raw}")
    print(f"  输出主目录:     {out_root}")
    print(f"  分片选择:       {args.shards}")
    print(f"  每分片视频数:   {args.per_shard}")
    print(f"  抽帧策略:       sample_fps={args.sample_fps}, max_frames={args.max_frames}")
    print(f"  手部模型路径:   {args.hand_model}")
    print(f"  质量门禁配置:   {args.gate_config}")
    print(f"  执行阶段:       {args.stage}")
    print("=" * 70)

    # 检查磁盘空间
    _check_disk_space(out_root, min_gb=10.0 if args.dry_run or args.limit_videos else 60.0)

    # 检查必要依赖模型
    if not Path(args.hand_model).is_file():
        raise FileNotFoundError(f"MediaPipe 手部模型未找到: {args.hand_model}")
    if not Path(args.gate_config).is_file():
        raise FileNotFoundError(f"门禁配置文件未找到: {args.gate_config}")
    if not Path(args.audit_config).is_file():
        raise FileNotFoundError(f"审核配置文件未找到: {args.audit_config}")

    duplicate_links = []
    extract_stats = {}
    summary = {}

    # Stage 1: 提取
    if args.stage in ("all", "extract"):
        extract_stats = stage_extract(args, pool_dir)
        if args.dry_run or args.stage == "extract":
            print("\n[+] 提取阶段完成或处于 dry-run，流程退出。")
            return

    # Stage 2: 去重
    if args.stage in ("all", "dedup"):
        dedup_res = stage_dedup(pool_dir, prov_dir)
        duplicate_links = dedup_res.get("links", [])
    elif (prov_dir / "duplicate_audit.json").is_file():
        duplicate_links = _load_json(prov_dir / "duplicate_audit.json").get("links", [])

    # Stage 3: 划分与配对
    if args.stage in ("all", "finalize"):
        summary = stage_finalize(
            pool_dir=pool_dir,
            release_dir=release_dir,
            audit_config_path=args.audit_config,
            duplicate_links=duplicate_links,
            seed=args.seed,
        )

    # Stage 4: 校验
    if args.stage in ("all", "verify"):
        stage_verify(release_dir, prov_dir, check_hashes=args.check_hashes)

    total_time = time.monotonic() - t_start
    print("\n" + "=" * 70)
    print(f"[ALL DONE] 流水线执行成功! 总用时: {total_time:.1f} 秒 (~{total_time/3600:.2f} 小时)")
    print(f"  最终发布数据集: {release_dir}")
    print(f"  训练对清单:     {release_dir / 'pairs_train.jsonl'}")
    print(f"  严格训练对清单: {release_dir / 'strict/pairs_train.jsonl'}")
    print("=" * 70)


if __name__ == "__main__":
    main()
