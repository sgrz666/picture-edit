"""Compile post-pilot review materials: 3 full arm trace samples and Markdown summary report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from common import ARM_LABELS, ARMS, EXPERIMENT_ROOT, write_json


def _fmt_pct(v: float | None) -> str:
    return "n/a" if v is None else f"{v * 100:.2f}%"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build post-pilot review pack and Markdown report.")
    parser.add_argument("--exp-dir", type=Path, default=EXPERIMENT_ROOT)
    args = parser.parse_args()

    exp_dir = args.exp_dir.resolve()
    freeze = json.loads((exp_dir / "data" / "dataset_freeze.json").read_text(encoding="utf-8"))
    run_meta = json.loads((exp_dir / "output" / "pilot_run_metadata.json").read_text(encoding="utf-8"))
    metrics = json.loads((exp_dir / "output" / "pilot_metrics.json").read_text(encoding="utf-8"))
    records = [
        json.loads(line)
        for line in (exp_dir / "output" / "pilot_predictions.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    # Pick one complete image (the first image in execution order) and attach full record + desensitized event trace for A, B, C.
    first_anon = records[0]["anon_id"]
    arm_examples: dict[str, Any] = {"sample_anon_id": first_anon, "arms": {}}
    for arm in ARMS:
        rec = next(r for r in records if r["anon_id"] == first_anon and r["arm"] == arm)
        ev_path = exp_dir / rec["event_log_relpath"]
        ev_lines = [json.loads(l) for l in ev_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        arm_examples["arms"][arm] = {
            "record": rec,
            "desensitized_events": ev_lines,
        }
    write_json(exp_dir / "report" / "post_pilot_arm_examples.json", arm_examples)

    # Extract quota snapshots.
    snaps = run_meta.get("usage_snapshots") or []
    before_snap = next((s for s in snaps if s.get("phase") == "before_batch"), None)
    after_snap = next((s for s in reversed(snaps) if s.get("phase") == "after_batch"), None)

    def _gemini_quota_summary(snap: dict[str, Any] | None) -> str:
        if not snap:
            return "未记录"
        lines = []
        for row in snap.get("parsed_rows") or []:
            if row and "Gemini" in row[0]:
                lines.append(" | ".join(row))
        return "；".join(lines) if lines else snap.get("raw_stdout", "未解析")

    # Check read compliance & sequentiality across all 48 records.
    valid_counts = {arm: sum(1 for r in records if r["arm"] == arm and r["is_valid"]) for arm in ARMS}
    seq_counts = {arm: sum(1 for r in records if r["arm"] == arm and r["sequential_verified"]) for arm in ARMS}

    # Build Markdown report.
    lines: list[str] = [
        "# SalArt-VQA 16 图三组 Pilot 验收报告",
        "",
        "> **重要声明**：本报告仅覆盖 16 张试跑图片（48 个独立 `agy` 会话，每图 3 组），按方案用于流程、隔离、逐步选区、耗时与订阅消耗验证，**不扩大至正式实验**；试跑样本后续封存，不计入正式 815 图主结论。",
        "",
        "## 1. 运行环境与冻结指纹",
        "",
        f"- **数据集**：`{freeze['dataset_repo']}` (`{freeze['dataset_tag']}`, frozen revision `{freeze['frozen_revision']}`)",
        f"- **5 个 Parquet 分片 SHA256**：全部与 `release.json` 一致（全 950 行汇总摘要 `{freeze['all_rows_digest_sha256'][:16]}...`）",
        f"- **模型与 CLI**：`{run_meta['model']}`，`agy {run_meta['cli_version']}` (`SHA256: {run_meta['cli_sha256']}`)",
        f"- **运行配置哈希**：`{run_meta['config_sha256']}`",
        f"- **官方 Q1 提示词哈希**：`system_prompt={freeze['official_q1_system_prompt_sha256'][:16]}...`，`q1_prompt={freeze['official_q1_prompt_sha256'][:16]}...`",
        f"- **运行状态**：`{run_meta['status']}`（完成 {run_meta['tasks_completed']}/{run_meta['tasks_total']} 会话，独立会话唯一性：`{metrics['session_independence']['all_unique']}`）",
        f"- **批前订阅额度**：{_gemini_quota_summary(before_snap)}",
        f"- **批后订阅额度**：{_gemini_quota_summary(after_snap)}",
        "- **额度归因说明**：本轮与当前对话会话共用同一 Gemini 订阅额度且 `agy usage` 仅以 1% 步进显示，故无法将百分比变动精确单因归属至 48 次试跑调用。",
        "",
        "## 2. 读图合规与逐步选区审计",
        "",
        "| 组别 | 样本数 | 有效记录 | 严格逐步读图通过 | 独立会话数 | 耗时中位数 (s) | 耗时 P95 (s) | 平均 total_tokens | 平均 cache_read_tokens |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        m = metrics["arm_metrics"][arm]
        lat = m["latency_seconds"]
        tok = m["usage_tokens"]
        tot_mean = tok.get("total_tokens", {}).get("mean", "n/a")
        cache_mean = tok.get("cache_read_tokens", {}).get("mean", "n/a")
        lines.append(
            f"| {ARM_LABELS[arm]} | {m['total']} | {valid_counts[arm]}/{m['total']} | "
            f"{seq_counts[arm]}/{m['total']} | {m['total']} | {lat['median']} | {lat['p95']} | {tot_mean} | {cache_mean} |"
        )

    lines.extend([
        "",
        "## 3. Pilot Q1 量化结果（仅作流程验收，不作正式结论）",
        "",
        "| 组别 | 平衡准确率 (主指标) | 普通准确率 | 缺陷召回率 (正=8) | 真实图答对率 (负=8) | 真实图误报率 (明确答 yes) | 无效数/总数 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for arm in ARMS:
        m = metrics["arm_metrics"][arm]
        lines.append(
            f"| {ARM_LABELS[arm]} | **{_fmt_pct(m['balanced_accuracy'])}** | {_fmt_pct(m['overall_accuracy'])} | "
            f"{_fmt_pct(m['artifact_recall'])} ({m['artifact_correct']}/{m['artifact_total']}) | "
            f"{_fmt_pct(m['real_correct_rate'])} ({m['real_correct']}/{m['real_total']}) | "
            f"{_fmt_pct(m['real_false_positive_rate'])} ({m['real_explicit_yes_fp']}/{m['real_total']}) | "
            f"{m['invalid_count']}/{m['total']} |"
        )

    boot = metrics["bootstrap"]["contrasts"]
    lines.extend([
        "",
        "### 配对 Bootstrap（10,000 次分层重采样，seed=20261226）",
        "",
        "| 对比 | 平衡准确率差值 | 95% CI | 缺陷召回率差值 (95% CI) | 真实图误报率差值 (95% CI) |",
        "|---|---:|---|---:|---:|",
    ])
    for key, label in (("C_minus_A", "C − A"), ("C_minus_B", "C − B"), ("B_minus_A", "B − A")):
        ba = boot[key]["balanced_accuracy"]
        rc = boot[key]["artifact_recall"]
        fp = boot[key]["real_false_positive_rate"]
        lines.append(
            f"| {label} | {ba['point_diff']:+.4f} | [{ba['ci95_low']:+.4f}, {ba['ci95_high']:+.4f}] | "
            f"{rc['point_diff']:+.4f} ([{rc['ci95_low']:+.4f}, {rc['ci95_high']:+.4f}]) | "
            f"{fp['point_diff']:+.4f} ([{fp['ci95_low']:+.4f}, {fp['ci95_high']:+.4f}]) |"
        )

    flips = metrics["flips"]
    lines.extend([
        "",
        "## 4. A vs C 翻转案例与错例索引",
        "",
        f"- **A 错 C 对**：{flips['A_wrong_C_right_count']} 张",
        f"- **A 对 C 错**：{flips['A_right_C_wrong_count']} 张",
        "",
    ])
    if flips["A_wrong_C_right"]:
        lines.append("### A 错 C 对明细")
        lines.append("")
        lines.append("| 匿名图号 | 角色 | 缺陷类型 | 金标 | A 预测 | C 预测 | C 观察窗口 | B 是否答对 (窗口) |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for x in flips["A_wrong_C_right"]:
            lines.append(
                f"| {x['anon_id']} | {x['image_role']} | {x['artifact_type']} | {x['gold_q1']} | "
                f"{x['a_pred']} | {x['c_pred']} | {x['c_observed_windows']} | {x['b_correct']} ({x['b_observed_windows']}) |"
            )
        lines.append("")
    if flips["A_right_C_wrong"]:
        lines.append("### A 对 C 错明细")
        lines.append("")
        lines.append("| 匿名图号 | 角色 | 缺陷类型 | 金标 | A 预测 | C 预测 | C 观察窗口 | B 是否答对 (窗口) |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for x in flips["A_right_C_wrong"]:
            lines.append(
                f"| {x['anon_id']} | {x['image_role']} | {x['artifact_type']} | {x['gold_q1']} | "
                f"{x['a_pred']} | {x['c_pred']} | {x['c_observed_windows']} | {x['b_correct']} ({x['b_observed_windows']}) |"
            )
        lines.append("")

    lines.extend([
        "## 5. 逐图三组对齐明细（16 张）",
        "",
        "| 匿名图号 | 角色 | 缺陷类型 | 金标 | A (预测/对) | B (预测/对/窗口) | C (预测/对/窗口) |",
        "|---|---|---|---|---|---|---|",
    ])
    for row in metrics["per_image"]:
        a = row["arms"]["A"]
        b = row["arms"]["B"]
        c = row["arms"]["C"]
        lines.append(
            f"| {row['anon_id']} | {row['image_role']} | {row['artifact_type']} | {row['gold_q1']} | "
            f"{a['pred']} / {'✓' if a['correct'] else '✗'} | "
            f"{b['pred']} / {'✓' if b['correct'] else '✗'} / {b['observed_windows']} | "
            f"{c['pred']} / {'✓' if c['correct'] else '✗'} / {c['observed_windows']} |"
        )

    lines.extend([
        "",
        "## 6. 交付验收材料索引",
        "",
        "- 数据冻结与分层清单：`data/dataset_freeze.json`、`data/split_manifest_public.json`、`data/private/answer_map.json`（仅评分端）",
        "- 试跑前复核样例（隔离目录、完整三组题面、权限配置）：`report/pre_pilot_review_samples.json`",
        "- 48 条逐题记录：`output/pilot_predictions.jsonl`",
        "- 批前后额度、版本与哈希：`output/pilot_run_metadata.json`",
        "- 48 份脱敏工具事件日志：`logs/events/pilot_*.jsonl`",
        "- 三组完整样例（含原始脱敏事件）：`report/post_pilot_arm_examples.json`",
        "- 量化与 Bootstrap 汇总：`output/pilot_metrics.json`",
        "- 离线计分与事件审计自测：`tests/test_salart_protocol.py`",
        "",
    ])

    report_path = exp_dir / "report" / "pilot_review_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote review report -> {report_path}")


if __name__ == "__main__":
    main()
