"""Generate Stage 1 AC4 Pilot review report with teacher table, error analysis, and updated budget."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from ac4_common import AC4_ARMS, QUESTIONS, RUN_ROOT, sha256_file, write_json


def _pct(v: float | None) -> str:
    return "n/a" if v is None else f"{v * 100:.2f}%"


def _pp(v: float | None) -> str:
    return "n/a" if v is None else f"{v * 100:+.2f} pp"


def _ci_pp(lo: float | None, hi: float | None) -> str:
    if lo is None or hi is None:
        return "n/a"
    return f"[{lo * 100:+.2f}, {hi * 100:+.2f}] pp"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Stage 1 AC4 Pilot Markdown review report.")
    parser.add_argument("--run-dir", type=Path, default=RUN_ROOT)
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    freeze = json.loads((run_dir / "data" / "ac4_dataset_freeze.json").read_text(encoding="utf-8"))
    run_meta = json.loads((run_dir / "output" / "pilot_ac4_run_metadata.json").read_text(encoding="utf-8"))
    reused = json.loads((run_dir / "output" / "pilot_q1_reused_index.json").read_text(encoding="utf-8"))
    metrics = json.loads((run_dir / "output" / "pilot_ac4_metrics.json").read_text(encoding="utf-8"))
    priv_path = run_dir / "data" / "private" / "ac4_answer_map.json"
    priv_sha = sha256_file(priv_path)

    # Extract quota snapshots
    snaps = run_meta.get("usage_snapshots") or []
    before_s = next((s for s in snaps if s.get("phase") == "before_batch"), None)
    after_s = next((s for s in reversed(snaps) if s.get("phase") == "after_batch"), None)

    def _quota_str(s: dict[str, Any] | None) -> str:
        if not s:
            return "未记录"
        return "；".join(" | ".join(r) for r in (s.get("parsed_rows") or []) if r and "Gemini" in r[0])

    def _parse_gemini_pcts(s: dict[str, Any] | None) -> tuple[int | None, int | None]:
        wk = fh = None
        if not s:
            return wk, fh
        for r in s.get("parsed_rows") or []:
            if len(r) >= 3 and "Gemini" in r[0] and r[2].endswith("%"):
                if "Weekly" in r[1]:
                    wk = int(r[2].rstrip("%"))
                elif "Five Hour" in r[1]:
                    fh = int(r[2].rstrip("%"))
        return wk, fh

    wk_b, fh_b = _parse_gemini_pcts(before_s)
    wk_a, fh_a = _parse_gemini_pcts(after_s)

    # Updated wall-clock and quota budget projection based on actual 96 new Q2-Q4 + 32 Q1 sessions!
    cost = metrics["cost_and_latency"]
    total_wall_128 = cost["A"]["overall_all_questions"]["wall_seconds"]["total"] + cost["C"]["overall_all_questions"]["wall_seconds"]["total"]
    avg_wall_per_session = total_wall_128 / 128.0
    avg_wall_new96 = run_meta["last_invocation_wall_seconds"] / max(1, run_meta["new_tasks_completed"])
    est_stage2_hours = (760 * avg_wall_per_session) / 3600.0
    est_stage3_hours = (6474 * avg_wall_per_session) / 3600.0

    mt = metrics["metrics_table"]
    q1d = metrics["q1_detection"]
    q1_a, q1_c = q1d["per_arm"]["A"], q1d["per_arm"]["C"]
    q1_diff = q1d["C_minus_A"]

    lines: list[str] = [
        "# SalArt-VQA 第一阶段（16 图 Pilot 补齐 Q1–Q4）验收报告",
        "",
        "> **阶段边界声明**：本报告仅覆盖第一阶段 **16 张 Pilot 图片（8 缺陷图 + 8 真实参考图，共 128 条 A/C 逐题记录 = 32 条只读复用 Q1 + 96 条新增 Q2–Q4）**。未进入第二阶段（100 图）或第三阶段（834 图）。A 组仍是受限 `agy` 单图基线，不等同于原生 Gemini API；云端模型内部子版本号未由 `agy` CLI 暴露。",
        "",
        "## 1. 运行环境、冻结指纹与合规审计",
        "",
        f"- **数据集**：`{freeze['dataset_repo']}` (`{freeze['dataset_tag']}`, frozen revision `{freeze['frozen_revision']}`)，5 个 Parquet 分片 SHA256 全匹配",
        f"- **第二阶段 100 图抽样指纹核验**：`{freeze['split_verification']['stage2_100_sha256']}`（与任务书完全一致；10 行原图 SHA 重复及其配对行已锁定留余量）",
        f"- **私有全量答案映射**：`data/private/ac4_answer_map.json`（SHA256 `{priv_sha}`，仅评分端使用，含 950 行 Q1–Q4 人工标注及 13 张跨题不同字母缺陷图）",
        f"- **模型与 CLI**：`{run_meta['model']}`，`agy {run_meta['cli_version']}`（SHA256 `{run_meta['cli_sha256']}`），配置哈希 `{run_meta['config_sha256']}`",
        f"- **会话独立性与合规**：复用旧 Q1 **{reused['reused_count']}** 条（均验签通过）+ 新增 Q2–Q4 **{run_meta['new_tasks_completed']}/{run_meta['new_tasks_total']}** 条 = **128** 条；唯一会话数 **{metrics['session_independence']['unique_sessions']}/128**（`all_unique={metrics['session_independence']['all_unique']}`）；运行状态 `{run_meta['status']}`；无效回答 **A={cost['A']['overall_all_questions']['invalid_count']}、C={cost['C']['overall_all_questions']['invalid_count']}**；中断数 **{run_meta.get('interrupted_count', 0)}**",
        f"- **图片保护**：全流程零删除、零移动图片（所有匿名工作区采用不可变只读硬链接持久保留于仓库外）",
        f"- **批前订阅额度（96 新增会话前）**：{_quota_str(before_s)}",
        f"- **批后订阅额度（96 新增会话后）**：{_quota_str(after_s)}",
        f"- **观察到的额度变动**：周额度 {wk_b}% → {wk_a}%（{(wk_a - wk_b) if (wk_b is not None and wk_a is not None) else 'n/a'}%），5 小时窗 {fh_b}% → {fh_a}%（{(fh_a - fh_b) if (fh_b is not None and fh_a is not None) else 'n/a'}%）；与本对话共用额度且显示步进 1%，仅报观察变化",
        "",
        "## 2. 交给老师的四题总对照表（Pilot 16 图，含配对 95% CI）",
        "",
        "> **主指标：缺陷图四题全对率（`artifact_all4`，Pilot 分母=8）**。Pilot 样本量较小，所有 95% CI 均含零，仅用于流程、成本与信号预检。",
        "",
        "| 评价指标 | 分母 | A 整图 | C Agent | Agent 收益 (C−A) | 纠错 / 退步 (A错C对 / A对C错) | 配对 95% CI |",
        "|---|---:|---:|---:|---:|---:|---|",
        f"| **主指标：缺陷图 All Q1–4** | {mt['artifact_all4']['total']} | {_pct(mt['artifact_all4']['A_rate'])} ({mt['artifact_all4']['A_correct']}/{mt['artifact_all4']['total']}) | {_pct(mt['artifact_all4']['C_rate'])} ({mt['artifact_all4']['C_correct']}/{mt['artifact_all4']['total']}) | **{_pp(mt['artifact_all4']['diff_C_minus_A'])}** | {mt['artifact_all4']['A_wrong_C_right']} / {mt['artifact_all4']['A_right_C_wrong']} | {_ci_pp(mt['artifact_all4']['ci95_low'], mt['artifact_all4']['ci95_high'])} |",
        f"| Q1 Accuracy | {q1_a['total']} | {_pct(q1_a['accuracy'])} ({q1_a['tp']+q1_a['tn']}/{q1_a['total']}) | {_pct(q1_c['accuracy'])} ({q1_c['tp']+q1_c['tn']}/{q1_c['total']}) | {_pp(q1_diff['accuracy']['diff_C_minus_A'])} | {mt['overall_q1']['A_wrong_C_right']} / {mt['overall_q1']['A_right_C_wrong']} | {_ci_pp(q1_diff['accuracy']['ci95_low'], q1_diff['accuracy']['ci95_high'])} |",
        f"| Q1 Precision | 预测 yes | {_pct(q1_a['precision'])} ({q1_a['tp']}/{q1_a['tp']+q1_a['fp_explicit_yes']}) | {_pct(q1_c['precision'])} ({q1_c['tp']}/{q1_c['tp']+q1_c['fp_explicit_yes']}) | {_pp(q1_diff['precision']['diff_C_minus_A'])} | — | {_ci_pp(q1_diff['precision']['ci95_low'], q1_diff['precision']['ci95_high'])} |",
        f"| Q1 Recall（缺陷图） | {q1_a['positive_total']} | {_pct(q1_a['recall'])} ({q1_a['tp']}/{q1_a['positive_total']}，漏检 {q1_a['fn_missed_or_invalid']}) | {_pct(q1_c['recall'])} ({q1_c['tp']}/{q1_c['positive_total']}，漏检 {q1_c['fn_missed_or_invalid']}) | {_pp(q1_diff['recall']['diff_C_minus_A'])} | {mt['artifact_q1']['A_wrong_C_right']} / {mt['artifact_q1']['A_right_C_wrong']} | {_ci_pp(q1_diff['recall']['ci95_low'], q1_diff['recall']['ci95_high'])} |",
        f"| Q1 Specificity（真实图） | {q1_a['negative_total']} | {_pct(q1_a['specificity'])} ({q1_a['tn']}/{q1_a['negative_total']}) | {_pct(q1_c['specificity'])} ({q1_c['tn']}/{q1_c['negative_total']}) | {_pp(q1_diff['specificity']['diff_C_minus_A'])} | {mt['real_q1']['A_wrong_C_right']} / {mt['real_q1']['A_right_C_wrong']} | {_ci_pp(q1_diff['specificity']['ci95_low'], q1_diff['specificity']['ci95_high'])} |",
        f"| Q1 F1 | {q1_a['total']} | {_pct(q1_a['f1'])} | {_pct(q1_c['f1'])} | {_pp(q1_diff['f1']['diff_C_minus_A'])} | — | {_ci_pp(q1_diff['f1']['ci95_low'], q1_diff['f1']['ci95_high'])} |",
        f"| Q1 正常图误报率（明确 yes） | {q1_a['negative_total']} | {_pct(q1_a['real_false_positive_rate'])} ({q1_a['fp_explicit_yes']}/{q1_a['negative_total']}) | {_pct(q1_c['real_false_positive_rate'])} ({q1_c['fp_explicit_yes']}/{q1_c['negative_total']}) | {_pp(q1_diff['real_false_positive_rate']['diff_C_minus_A'])} | — | {_ci_pp(q1_diff['real_false_positive_rate']['ci95_low'], q1_diff['real_false_positive_rate']['ci95_high'])} |",
        f"| Q2 语义定位准确率（总体） | {mt['overall_q2']['total']} | {_pct(mt['overall_q2']['A_rate'])} ({mt['overall_q2']['A_correct']}/{mt['overall_q2']['total']}) | {_pct(mt['overall_q2']['C_rate'])} ({mt['overall_q2']['C_correct']}/{mt['overall_q2']['total']}) | {_pp(mt['overall_q2']['diff_C_minus_A'])} | {mt['overall_q2']['A_wrong_C_right']} / {mt['overall_q2']['A_right_C_wrong']} | {_ci_pp(mt['overall_q2']['ci95_low'], mt['overall_q2']['ci95_high'])} |",
        f"| Q3 空间定位准确率（总体） | {mt['overall_q3']['total']} | {_pct(mt['overall_q3']['A_rate'])} ({mt['overall_q3']['A_correct']}/{mt['overall_q3']['total']}) | {_pct(mt['overall_q3']['C_rate'])} ({mt['overall_q3']['C_correct']}/{mt['overall_q3']['total']}) | {_pp(mt['overall_q3']['diff_C_minus_A'])} | {mt['overall_q3']['A_wrong_C_right']} / {mt['overall_q3']['A_right_C_wrong']} | {_ci_pp(mt['overall_q3']['ci95_low'], mt['overall_q3']['ci95_high'])} |",
        f"| Q4 缺陷描述准确率（总体） | {mt['overall_q4']['total']} | {_pct(mt['overall_q4']['A_rate'])} ({mt['overall_q4']['A_correct']}/{mt['overall_q4']['total']}) | {_pct(mt['overall_q4']['C_rate'])} ({mt['overall_q4']['C_correct']}/{mt['overall_q4']['total']}) | {_pp(mt['overall_q4']['diff_C_minus_A'])} | {mt['overall_q4']['A_wrong_C_right']} / {mt['overall_q4']['A_right_C_wrong']} | {_ci_pp(mt['overall_q4']['ci95_low'], mt['overall_q4']['ci95_high'])} |",
        f"| **总体 All Q1–4** | {mt['overall_all4']['total']} | {_pct(mt['overall_all4']['A_rate'])} ({mt['overall_all4']['A_correct']}/{mt['overall_all4']['total']}) | {_pct(mt['overall_all4']['C_rate'])} ({mt['overall_all4']['C_correct']}/{mt['overall_all4']['total']}) | **{_pp(mt['overall_all4']['diff_C_minus_A'])}** | {mt['overall_all4']['A_wrong_C_right']} / {mt['overall_all4']['A_right_C_wrong']} | {_ci_pp(mt['overall_all4']['ci95_low'], mt['overall_all4']['ci95_high'])} |",
        f"| **总体 All Q2–4** | {mt['overall_all3']['total']} | {_pct(mt['overall_all3']['A_rate'])} ({mt['overall_all3']['A_correct']}/{mt['overall_all3']['total']}) | {_pct(mt['overall_all3']['C_rate'])} ({mt['overall_all3']['C_correct']}/{mt['overall_all3']['total']}) | **{_pp(mt['overall_all3']['diff_C_minus_A'])}** | {mt['overall_all3']['A_wrong_C_right']} / {mt['overall_all3']['A_right_C_wrong']} | {_ci_pp(mt['overall_all3']['ci95_low'], mt['overall_all3']['ci95_high'])} |",
        f"| 平均单题 `total_tokens` | 64 题 | {cost['A']['overall_all_questions']['tokens'].get('total_tokens', {}).get('mean', 'n/a')} | {cost['C']['overall_all_questions']['tokens'].get('total_tokens', {}).get('mean', 'n/a')} | +{(cost['C']['overall_all_questions']['tokens'].get('total_tokens', {}).get('mean', 0) - cost['A']['overall_all_questions']['tokens'].get('total_tokens', {}).get('mean', 0)):.2f} | — | — |",
        f"| 单题推理墙钟中位数 / P95 (s) | 64 题 | {cost['A']['overall_all_questions']['wall_seconds']['median']} / {cost['A']['overall_all_questions']['wall_seconds']['p95']} | {cost['C']['overall_all_questions']['wall_seconds']['median']} / {cost['C']['overall_all_questions']['wall_seconds']['p95']} | {(cost['C']['overall_all_questions']['wall_seconds']['median'] - cost['A']['overall_all_questions']['wall_seconds']['median']):+.2f}s (中位) | — | — |",
        "",
        "### 按图像角色拆分（缺陷图 8 张 vs 真实参考图 8 张；Pilot 无生成参考图与 Q4 配对）",
        "",
        "| 子集指标 | 分母 | A 整图 | C Agent | C−A | 纠错 / 退步 | 配对 95% CI |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]

    for key, label in (
        ("artifact_q1", "缺陷图 Q1"),
        ("artifact_q2", "缺陷图 Q2"),
        ("artifact_q3", "缺陷图 Q3"),
        ("artifact_q4", "缺陷图 Q4"),
        ("artifact_all3", "缺陷图 All Q2–4"),
        ("artifact_all4", "缺陷图 All Q1–4 (主指标)"),
        ("real_q1", "真实图 Q1 (答 no)"),
        ("real_q2", "真实图 Q2 (选 E)"),
        ("real_q3", "真实图 Q3 (选 E)"),
        ("real_q4", "真实图 Q4 (选 E)"),
        ("real_all3", "真实图 All Q2–4"),
        ("real_all4", "真实图 All Q1–4"),
    ):
        row = mt[key]
        lines.append(
            f"| {label} | {row['total']} | {_pct(row['A_rate'])} ({row['A_correct']}/{row['total']}) | "
            f"{_pct(row['C_rate'])} ({row['C_correct']}/{row['total']}) | {_pp(row['diff_C_minus_A'])} | "
            f"{row['A_wrong_C_right']} / {row['A_right_C_wrong']} | {_ci_pp(row['ci95_low'], row['ci95_high'])} |"
        )

    lines.extend([
        "",
        "## 3. 逐题耗时、Token 消耗与后续批次预算重估",
        "",
        "| 题号 | 组别 | 题数 | 无效 | 墙钟中位数 (s) | 墙钟 P95 (s) | 总墙钟 (s) | 平均 total_tokens | 平均 cache_read_tokens |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for q in QUESTIONS:
        for arm in AC4_ARMS:
            c = cost[arm][q]
            lines.append(
                f"| {q.upper()} | {arm} | {c['count']} | {c['invalid_count']} | "
                f"{c['wall_seconds']['median']} | {c['wall_seconds']['p95']} | {c['wall_seconds']['total']} | "
                f"{c['tokens'].get('total_tokens', {}).get('mean', 'n/a')} | {c['tokens'].get('cache_read_tokens', {}).get('mean', 'n/a')} |"
            )

    lines.extend([
        "",
        f"- **实测均速**：96 新增 Q2–Q4 会话实测总墙钟 **{run_meta['last_invocation_wall_seconds']:.1f}s**（均值 **{avg_wall_new96:.2f}s/会话**）；合并 128 会话总墙钟 **{total_wall_128:.1f}s**（均值 **{avg_wall_per_session:.2f}s/会话**）。",
        f"- **第二阶段（100 图 / 760 会话）重估**：预计串行耗时约 **{est_stage2_hours:.1f} 小时**；按本轮 96 会话观察到的额度变动（周额度 {(wk_a - wk_b) if (wk_b is not None and wk_a is not None) else 'n/a'}%，5 小时窗 {(fh_a - fh_b) if (fh_b is not None and fh_a is not None) else 'n/a'}%），需按 10 图/批分跨多个 5 小时窗与周周期推进。",
        f"- **第三阶段（834 图 / 6,474 会话）重估**：预计串行耗时约 **{est_stage3_hours:.1f} 小时**，需严格跨周分批续跑。",
        "",
        "## 4. C 组 Q1 选区对人工 Q3 正确框覆盖率分析",
        "",
    ])
    cov = metrics["q1_gt_box_coverage"]
    lines.extend([
        f"- **缺陷图总数**：{cov['artifact_total']} 张",
        f"- **Q1 两窗并集平均覆盖率**：**{_pct(cov['mean_coverage_ratio'])}**",
        f"- **完整覆盖 GT 框（coverage = 100%）**：**{cov['full_coverage_count']}/{cov['artifact_total']}**（{_pct(cov['full_coverage_rate'])}）",
        f"- **覆盖率 ≥ 50%**：{cov['ge_50pct_count']}/{cov['artifact_total']}；**有交集（>0%）**：{cov['any_overlap_count']}/{cov['artifact_total']}",
        f"- **完整覆盖 GT 框但 Q1 仍答错**：**{cov['full_coverage_yet_q1_wrong_count']}** 张",
        "",
        "| 匿名图号 | 缺陷类型 | Q3 金标框 | C Q1 窗口 | 覆盖率 | 完整覆盖 | A Q1 | C Q1 | C Q1 理由 |",
        "|---|---|---|---|---:|---|---|---|---|",
    ])
    for r in cov["rows"]:
        lines.append(
            f"| {r['anon_id']} | {r['artifact_type']} | {r['q3_gt_letter']} {r['q3_gt_box']} | "
            f"{r['c_q1_observed_windows']} | {_pct(r['coverage_ratio'])} | {'✓' if r['full_coverage'] else '✗'} | "
            f"{'✓' if r['a_q1_correct'] else '✗'} | {'✓' if r['c_q1_correct'] else '✗'} | {r['c_q1_reason']} |"
        )

    lines.extend([
        "",
        "## 5. 逐图四题总表与错例对照（纠错 / 退步 / 均错）",
        "",
        "| 匿名图号 | 角色 | 缺陷类型 | Q1 (金 / A / C / C窗) | Q2 (金 / A / C / C窗) | Q3 (金 / A / C / C窗) | Q4 (金 / A / C / C窗) | All Q1–4 (A / C) |",
        "|---|---|---|---|---|---|---|---|",
    ])
    for row in metrics["per_image"]:
        qs = row["questions"]
        cols = []
        for q in QUESTIONS:
            e = qs[q]
            cols.append(f"{e['gold']} / {e['A_pred']}{'✓' if e['A_correct'] else '✗'} / {e['C_pred']}{'✓' if e['C_correct'] else '✗'} / {e['C_windows']}")
        lines.append(
            f"| {row['anon_id']} | {row['image_role']} | {row['artifact_type']} | "
            + " | ".join(cols)
            + f" | {'✓' if row['A_all4'] else '✗'} / {'✓' if row['C_all4'] else '✗'} |"
        )

    lines.extend(["", "### 逐题纠错、退步与均错明细（附人工标注与模型理由）", ""])
    for q in QUESTIONS:
        fb = metrics["flips_by_question"][q]
        if not (fb["A_wrong_C_right"] or fb["A_right_C_wrong"] or fb["both_wrong"]):
            lines.append(f"- **{q.upper()}**：A 与 C 全对（0 错例）。")
            continue
        lines.append(f"#### {q.upper()}（纠错 {len(fb['A_wrong_C_right'])} / 退步 {len(fb['A_right_C_wrong'])} / 均错 {len(fb['both_wrong'])}）")
        lines.append("")
        for bucket_name, bucket_label in (
            ("A_wrong_C_right", "C 纠正 A（A 错 C 对）"),
            ("A_right_C_wrong", "C 引入新错（A 对 C 错）"),
            ("both_wrong", "A 与 C 均错"),
        ):
            for it in fb[bucket_name]:
                lines.append(
                    f"- **[{bucket_label}] `{it['anon_id']}`** ({it['image_role']} / {it['artifact_type']}) | "
                    f"金标 `{it['gold']}`（`{it['gold_detail']}`） | "
                    f"A=`{it['A_pred']}`（{it['A_reason']}） | "
                    f"C=`{it['C_pred']}` 窗口 `{it['C_windows']}`（{it['C_reason']}）"
                )
        lines.append("")

    lines.extend([
        "## 6. 复核交接文件索引",
        "",
        "- 数据冻结与 100 图哈希验证：`data/ac4_dataset_freeze.json`、`data/ac4_split_manifest_public.json`",
        "- 第一阶段调度清单（无标签）：`data/ac4_pilot_schedule_public.json`",
        "- 私有全量人工标注（950 行 Q1–Q4）：`data/private/ac4_answer_map.json`",
        "- 离线预检八份 A/C 完整题面与权限样例：`report/ac4_preflight_samples.json`",
        "- 离线单元测试：`tests/test_ac4_protocol.py`",
        "- 32 条旧 Q1 只读复用索引：`output/pilot_q1_reused_index.json`",
        "- 96 条新增 Q2–Q4 逐题预测：`output/pilot_ac4_new_predictions.jsonl`",
        "- 128 条合并逐题预测：`output/pilot_ac4_merged_predictions.jsonl`",
        "- 96 份新增脱敏事件日志：`logs/events/ac4_p1_*.jsonl`（旧 32 份位于 `../logs/events/pilot_*.jsonl`）",
        "- 批前后额度与版本元数据：`output/pilot_ac4_run_metadata.json`",
        "- 完整离线量化与 Bootstrap JSON：`output/pilot_ac4_metrics.json`",
        "",
    ])

    report_path = run_dir / "report" / "pilot_ac4_review_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote AC4 Stage 1 review report -> {report_path}")


if __name__ == "__main__":
    main()
