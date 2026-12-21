"""Deliverable reports, tables, and severe-defect bbox visualization for group evaluations."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping

from PIL import Image, ImageDraw, ImageFont

from ...config import assert_no_secrets
from .response_validator import is_severe_region_row


def _write_json(path: Path, payload: Any) -> None:
    assert_no_secrets(payload, context=path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_group_artifacts(
    judge_results_dir: Path,
    *,
    compiled_scores: Mapping[str, Any],
    compiled_rankings: Mapping[str, Any],
    candidate_mapping: Mapping[str, Mapping[str, Any]],
    reward_summary: Mapping[str, Any],
    metrics: Mapping[str, Any],
    candidate_images_by_cid: Mapping[str, Image.Image] | None = None,
) -> dict[str, Path]:
    """Write expected_scores.json, rankings.json, evidence.json, reward.json, evaluation.md, and severe_defects.png."""
    judge_results_dir = Path(judge_results_dir)
    judge_results_dir.mkdir(parents=True, exist_ok=True)

    expected_path = judge_results_dir / "expected_scores.json"
    rankings_path = judge_results_dir / "rankings.json"
    evidence_path = judge_results_dir / "evidence.json"
    reward_path = judge_results_dir / "reward.json"
    eval_md_path = judge_results_dir / "evaluation.md"

    _write_json(expected_path, compiled_scores)
    _write_json(rankings_path, compiled_rankings)

    evidence_payload = {
        "schema": "group_evidence_v1",
        "group_id": compiled_scores["group_id"],
        "candidates": [
            {
                "candidate_id": c["candidate_id"],
                "true_index": candidate_mapping[c["candidate_id"]]["true_index"],
                "overall_score": c["overall_score"],
                "overall_expected_score": c["overall_expected_score"],
                "overall_evidence": c["overall_evidence"],
                "anatomy_diagnosis": c["anatomy_diagnosis"],
                "correction_suggestions": c["correction_suggestions"],
                "regions": [
                    {
                        "region_id": r["region_id"],
                        "score": r["score"],
                        "expected_score": r["expected_score"],
                        "visibility": r["visibility"],
                        "error_type": r["error_type"],
                        "severity": r["severity"],
                        "bbox": r["bbox"],
                        "evidence": r["evidence"],
                        "correction_hint": r["correction_hint"],
                        **({k: r[k] for k in ("attributes", "gesture_mismatch", "confidence")}
                           if "attributes" in r else {}),
                    }
                    for r in c["regions"]
                ],
            }
            for c in compiled_scores["candidates"]
        ],
    }
    _write_json(evidence_path, evidence_payload)
    _write_json(reward_path, reward_summary)

    md_text = render_evaluation_markdown(
        compiled_scores=compiled_scores,
        compiled_rankings=compiled_rankings,
        candidate_mapping=candidate_mapping,
        reward_summary=reward_summary,
        metrics=metrics,
    )
    eval_md_path.write_text(md_text, encoding="utf-8")

    outputs: dict[str, Path] = {
        "expected_scores": expected_path,
        "rankings": rankings_path,
        "evidence": evidence_path,
        "reward": reward_path,
        "evaluation_md": eval_md_path,
    }
    if candidate_images_by_cid:
        vis_path = judge_results_dir / "severe_defects.png"
        render_severe_defects_board(compiled_scores, candidate_images_by_cid, vis_path)
        outputs["severe_defects_png"] = vis_path
    return outputs


def render_evaluation_markdown(
    *,
    compiled_scores: Mapping[str, Any],
    compiled_rankings: Mapping[str, Any],
    candidate_mapping: Mapping[str, Mapping[str, Any]],
    reward_summary: Mapping[str, Any],
    metrics: Mapping[str, Any],
) -> str:
    """Render Chinese per-image evaluation report, ranking matrix, and continuous reward table."""
    lines: list[str] = [
        f"# 组级语义奖励评价报告 — `{compiled_scores['group_id']}`",
        "",
        "## 1. 会话与完整性概览",
        f"- 模型：`{metrics.get('model')}`（思考强度：`{metrics.get('reasoning_effort')}`）",
        f"- 协议版本：`{compiled_scores.get('protocol_version')}` | 评分模式：`{compiled_scores.get('score_mode')}`",
        f"- 必读图片核验：`{metrics.get('required_files_read_count')}/{metrics.get('required_files_expected_count')}`"
        f" | 工具调用次数：`{metrics.get('tool_call_count')}` | 耗时：`{metrics.get('elapsed_s')}s`",
        f"- 视觉尝试 {metrics.get('attempts')} 次，含重试总耗时 {metrics.get('total_latency_s')} 秒，"
        f"额外 ROI {len(metrics.get('optional_files_read',[]))} 张，数值复核 {len(metrics.get('numeric_repairs',[]))} 项",
        f"- 已记录总 tokens {(metrics.get('total_usage') or {}).get('total_tokens','未知')}，"
        f"其中缓存读取另列 {(metrics.get('total_usage') or {}).get('cache_read_tokens','未知')}",
        f"- 会话摘要（SHA256）：`{metrics.get('session_sha256')}` | 缓存命中：`{metrics.get('cache_hit')}`",
        "",
        "## 2. 整体与局部排序矩阵（从优到劣，支持并列）",
        "",
        "| 维度 | 排序分组（高→低） | 排除（不可评价） | 排序依据 |",
        "| --- | --- | --- | --- |",
    ]
    for dim, info in compiled_rankings["dimensions"].items():
        groups_str = " > ".join(
            ("(" + " = ".join(g) + ")" if len(g) > 1 else g[0]) for g in info["rank_groups"]
        ) or "—"
        excl_str = ", ".join(info["excluded"]) if info["excluded"] else "无"
        ev = str(info["evidence"]).replace("\n", " ").replace("|", "/")
        lines.append(f"| `{dim}` | {groups_str} | {excl_str} | {ev} |")

    lines.extend([
        "",
        "## 3. 连续 Reward 对照表（离散整数 vs 期望评分 vs 局部排序）",
        "",
        "| 匿名编号 | 真实索引 | 整体整数分 | 整体期望分(0-4) | 整体归一化 | 整体平均名次 | 严重结构异常 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ])
    overall_rank = compiled_rankings["dimensions"].get("overall", {})
    avg_ranks = overall_rank.get("average_ranks", {})
    for c in compiled_scores["candidates"]:
        cid = c["candidate_id"]
        tidx = candidate_mapping[cid]["true_index"]
        ar = avg_ranks.get(cid)
        ar_str = f"{ar:.2f}" if ar is not None else "—"
        anat = "是" if c["anatomy_diagnosis"]["severe_anatomy_defect"] else "否"
        lines.append(
            f"| `{cid}` | `{tidx:04d}` | {c['overall_score']} | {c['overall_expected_score']:.3f} "
            f"| {c['overall_normalized_reward']:.4f} | {ar_str} | {anat} |"
        )

    lines.extend(["", "## 4. 逐图中文评价与区域概率分布详情", ""])
    for c in compiled_scores["candidates"]:
        cid = c["candidate_id"]
        tidx = candidate_mapping[cid]["true_index"]
        dist = c["overall_distribution"]
        dist_str = "/".join(str(dist[str(k)]) for k in range(5))
        lines.extend([
            f"### {cid}（真实候选 `{tidx:04d}`）",
            f"- **整体评分**：整数 `{c['overall_score']}` | 分布(0/1/2/3/4%) `{dist_str}` | 期望 `{c['overall_expected_score']:.3f}`",
            f"- **整体依据**：{c['overall_evidence']}",
            f"- **人体结构诊断**：严重异常=`{c['anatomy_diagnosis']['severe_anatomy_defect']}` — {c['anatomy_diagnosis']['summary']}",
            "",
            "| 区域 | 整数分 | 概率分布(0/1/2/3/4%) | 期望(0-4) | 归一化 | 可见性 | 错误类别 | 严重度 | BBox | 视觉依据 |",
            "| --- | ---: | --- | ---: | ---: | --- | --- | --- | --- | --- |",
        ])
        for r in c["regions"]:
            rdist = r["score_distribution"]
            rdist_str = "/".join(str(rdist[str(k)]) for k in range(5)) if rdist else "null"
            sc = str(r["score"]) if r["score"] is not None else "null"
            exp = f"{r['expected_score']:.3f}" if r["expected_score"] is not None else "null"
            norm = f"{r['expected_normalized_reward']:.4f}" if r["expected_normalized_reward"] is not None else "null"
            box = str(r["bbox"]) if r["bbox"] is not None else "null"
            ev = str(r["evidence"]).replace("\n", " ").replace("|", "/")
            lines.append(
                f"| `{r['region_id']}` | {sc} | {rdist_str} | {exp} | {norm} "
                f"| `{r['visibility']}` | `{r['error_type']}` | `{r['severity']}` | `{box}` | {ev} |"
            )
        if c["correction_suggestions"]:
            lines.append("")
            lines.append("- **修复建议**：" + "；".join(c["correction_suggestions"]))
        lines.append("")

    if reward_summary.get("ablation_e1_e2_e4"):
        lines.extend([
            "## 5. E1（整组整数）vs E2（整组期望）vs E4（期望+排名）离线编译对照",
            "```json",
            json.dumps(reward_summary["ablation_e1_e2_e4"], ensure_ascii=False, indent=2),
            "```",
            "",
        ])
    if reward_summary.get("floor_sensitivity"):
        lines += ["", "## 6. 同份回执的方差门槛对照", "",
                  "| 标准差门槛 | 评分口径 | 激活区域数 | 非零优势数 |", "|---|---|---|---|"]
        for floor, report in reward_summary["floor_sensitivity"].items():
            for key,label in (("E1_group_integer","整数"),("E2_group_expected","主观期望"),
                              ("E4_expected_plus_rank_0.2","主观期望与 20% 排名")):
                row=report[key]
                lines.append(f"| {floor} | {label} | {row['active_regions']} | {row['nonzero_adv_entries']} |")
    return "\n".join(lines) + "\n"


def render_severe_defects_board(
    compiled_scores: Mapping[str, Any],
    candidate_images_by_cid: Mapping[str, Image.Image],
    output_path: Path,
) -> Path:
    """Draw severe-defect and notable-defect bounding boxes onto a multi-candidate contact sheet."""
    cands = compiled_scores["candidates"]
    if not cands:
        raise ValueError("No candidates to visualize")
    first_im = next(iter(candidate_images_by_cid.values()))
    orig_w, orig_h = first_im.size
    ratio = min(1.0, 420 / max(orig_w, orig_h))
    pw, ph = max(1, round(orig_w * ratio)), max(1, round(orig_h * ratio))
    cols = min(4, len(cands))
    rows = math.ceil(len(cands) / cols)
    margin, gap, header_h, tile_head = 16, 12, 42, 46
    tile_w, tile_h = pw + 12, ph + tile_head + 8
    canvas_w = 2 * margin + cols * tile_w + (cols - 1) * gap
    canvas_h = header_h + rows * tile_h + (rows - 1) * gap + margin

    board = Image.new("RGB", (canvas_w, canvas_h), "#f0f2f5")
    draw = ImageDraw.Draw(board)
    title_font = ImageFont.load_default(size=18)
    label_font = ImageFont.load_default(size=12)
    draw.text(
        (margin, 12),
        f"Defect Localization Board ({compiled_scores['group_id']}) - Red: Severe (<=1), Orange: Obvious (2)",
        fill="#1c242b",
        font=title_font,
    )

    for idx, c in enumerate(cands):
        cid = c["candidate_id"]
        im = candidate_images_by_cid[cid].convert("RGB").resize((pw, ph), Image.Resampling.LANCZOS)
        idraw = ImageDraw.Draw(im)
        severe_cnt = 0
        for r in c["regions"]:
            box = r.get("bbox")
            if box is None:
                continue
            severe = is_severe_region_row(r) or (r["score"] is not None and r["score"] <= 1)
            obvious = (r["score"] is not None and r["score"] == 2)
            if not (severe or obvious):
                continue
            if severe:
                severe_cnt += 1
            color = (220, 38, 38) if severe else (234, 138, 22)
            x1, y1, x2, y2 = [v * s / 1000.0 for v, s in zip(box, (pw, ph, pw, ph))]
            idraw.rectangle((x1, y1, x2, y2), outline=color, width=3 if severe else 2)
            tag = f"{r['region_id']}:{r['error_type']}({r['score']})"
            idraw.text((x1 + 2, max(0.0, y1 - 13)), tag[:28], fill=color, font=label_font)

        row_i, col_i = divmod(idx, cols)
        tx = margin + col_i * (tile_w + gap)
        ty = header_h + row_i * (tile_h + gap)
        draw.rectangle((tx, ty, tx + tile_w - 1, ty + tile_h - 1), fill="white")
        draw.text(
            (tx + 6, ty + 6),
            f"{cid} | overall={c['overall_score']} (E={c['overall_expected_score']:.2f})",
            fill="#1c242b",
            font=label_font,
        )
        draw.text(
            (tx + 6, ty + 23),
            f"severe_regions={severe_cnt} | anatomy_defect={c['anatomy_diagnosis']['severe_anatomy_defect']}",
            fill="#991b1b" if severe_cnt else "#166534",
            font=label_font,
        )
        board.paste(im, (tx + 6, ty + tile_head))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    board.save(output_path, format="PNG")
    return output_path
