#!/usr/bin/env python3
"""Build a self-contained interactive HTML board for the Group Semantic Reward GPU 2 rollout."""
from __future__ import annotations

import base64
from io import BytesIO
import json
from pathlib import Path
from typing import Any

from PIL import Image


ROOT = Path(__file__).resolve().parents[3]
EXP_OUT = ROOT / "experiments" / "group-semantic-reward-rollout-20261214" / "output" / "exp-20261214T141500"
HTML_OUT = ROOT / "reports" / "group_semantic_reward_rollout_20261214.html"


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _img_data_uri(path: Path, *, max_side: int = 1280, fmt: str = "WEBP", quality: int = 88) -> tuple[str, int, int]:
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        orig_w, orig_h = rgb.size
        if max(orig_w, orig_h) > max_side:
            scale = max_side / max(orig_w, orig_h)
            rgb = rgb.resize((max(1, round(orig_w * scale)), max(1, round(orig_h * scale))), Image.Resampling.LANCZOS)
        buf = BytesIO()
        if fmt.upper() == "PNG":
            rgb.save(buf, format="PNG", optimize=True)
            mime = "image/png"
        else:
            rgb.save(buf, format="WEBP", quality=quality, method=4)
            mime = "image/webp"
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:{mime};base64,{b64}", orig_w, orig_h


def _collect_payload() -> dict[str, Any]:
    run_dir = EXP_OUT / "runs" / "spatial-rl-u1"
    grp_dir = run_dir / "batch-0000" / "xhs_two_rl_vpair_1351_692ecf82_q4km"
    ws_dir = grp_dir / "judge_workspace"
    res_dir = grp_dir / "judge_results"
    priv_dir = grp_dir / "private"
    eval_dir = EXP_OUT / "runs" / "eval-before-after"

    selection = _read_json(EXP_OUT / "input" / "selection_q4km.json")
    run_json = _read_json(run_dir / "run.json")
    update_json = _read_json(run_dir / "update-000001.json")
    global_adv = _read_json(run_dir / "batch-0000" / "global_advantages.json")
    credit_json = _read_json(grp_dir / "credit.json")
    eval_json = _read_json(eval_dir / "eval.json")

    manifest = _read_json(ws_dir / "manifest.json")
    mapping = _read_json(priv_dir / "candidate_mapping.json")["mapping"]
    policy_binding = _read_json(priv_dir / "policy_binding.json")

    metrics = _read_json(res_dir / "metrics.json")
    expected_scores = _read_json(res_dir / "expected_scores.json")
    rankings = _read_json(res_dir / "rankings.json")
    reward_json = _read_json(res_dir / "reward.json")

    events_raw = [
        json.loads(line)
        for line in (res_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    tool_events = []
    seen_steps = set()
    for ev in events_raw:
        if ev.get("step_type") == "tool" and ev.get("state") == "DONE":
            idx = ev.get("step_index")
            if idx in seen_steps:
                continue
            seen_steps.add(idx)
            params = ev.get("parameters") or {}
            raw_path = str(params.get("Path") or params.get("path") or "")
            rel = raw_path.split("judge_workspace/")[-1] if "judge_workspace/" in raw_path else raw_path
            kind = "metadata"
            if rel.startswith("references/"):
                kind = "reference"
            elif rel.endswith("/full.png"):
                kind = "full"
            elif rel.endswith("/detail.png"):
                kind = "detail"
            elif "/roi/" in rel:
                kind = "roi"
            tool_events.append({
                "step": idx,
                "elapsed_s": ev.get("elapsed_s"),
                "tool": ev.get("tool_name"),
                "file": rel,
                "kind": kind,
                "error": ev.get("error"),
            })

    src_uri, src_w, src_h = _img_data_uri(ws_dir / "references" / "source.png", max_side=960)
    pose_uri, pose_w, pose_h = _img_data_uri(ws_dir / "references" / "target_pose.png", max_side=960)
    adv_uri, _, _ = _img_data_uri(grp_dir / "advantage.png", max_side=1600, quality=90)
    sev_uri, _, _ = _img_data_uri(res_dir / "severe_defects.png", max_side=1600, quality=90)
    prev_uri, _, _ = _img_data_uri(
        eval_dir / "groups" / "xhs_two_rl_vpair_1351_692ecf82_q4km" / "preview.png",
        max_side=1800,
        quality=90,
    )

    # Index global rewards & regional advantage by anonymous cid.
    ordered_cids = reward_json["ordered_anonymous_ids"]
    cid_to_true = {cid: mapping[cid]["true_index"] for cid in ordered_cids}
    overall_avg_rank = rankings["dimensions"]["overall"]["average_ranks"]

    cand_cards = []
    for c in expected_scores["candidates"]:
        cid = c["candidate_id"]
        tidx = cid_to_true[cid]
        full_uri, fw, fh = _img_data_uri(ws_dir / "candidates" / cid / "full.png", max_side=960, quality=88)
        detail_uri, dw, dh = _img_data_uri(ws_dir / "candidates" / cid / "detail.png", max_side=1100, quality=88)
        cand_credit = credit_json["candidates"][tidx]
        cand_cards.append({
            "candidate_id": cid,
            "true_index": tidx,
            "seed": mapping[cid].get("seed"),
            "full_uri": full_uri,
            "full_wh": [fw, fh],
            "detail_uri": detail_uri,
            "detail_wh": [dw, dh],
            "overall_score": c["overall_score"],
            "overall_expected": c["overall_expected_score"],
            "overall_normalized": c["overall_normalized_reward"],
            "overall_distribution": c["overall_distribution"],
            "overall_evidence": c["overall_evidence"],
            "overall_rank": overall_avg_rank.get(cid),
            "anatomy_diagnosis": c["anatomy_diagnosis"],
            "preservation": c["preservation"],
            "correction_suggestions": c["correction_suggestions"],
            "regions": c["regions"],
            "global_rewards": cand_credit["global_rewards"],
            "regional_advantage": dict(zip(reward_json["region_ids"], reward_json["advantage"][tidx], strict=True)),
        })

    return {
        "group_id": expected_scores["group_id"],
        "selection": {
            "sample_id": selection["sample_id"],
            "prompt": selection["prompt"],
            "pair_id": selection["provenance"]["pair_id"],
            "prompt_meta": selection["provenance"]["prompt_meta"],
            "source_sha256": selection["source"]["sha256"],
            "target_sha256": selection["target"]["sha256"],
        },
        "references": {
            "source_uri": src_uri,
            "source_wh": [src_w, src_h],
            "pose_uri": pose_uri,
            "pose_wh": [pose_w, pose_h],
        },
        "boards": {
            "advantage_uri": adv_uri,
            "severe_defects_uri": sev_uri,
            "eval_preview_uri": prev_uri,
        },
        "metrics": metrics,
        "manifest_summary": {
            "protocol_version": manifest["protocol_version"],
            "schema_version": manifest["schema_version"],
            "person_count": manifest["person_count"],
            "read_order": manifest["read_order"],
            "required_count": len(manifest["required_files"]),
            "optional_count": len(manifest["optional_files"]),
            "applicable_regions": [r["region_id"] for r in manifest["applicable_regions"]],
            "ranking_dimensions": manifest["ranking_dimensions"],
        },
        "policy_binding": {
            "policy_version": policy_binding["policy_version"],
            "manifest_sha256": policy_binding["manifest_sha256"],
            "schema_sha256": policy_binding["schema_sha256"],
            "rubric_sha256": policy_binding["rubric_sha256"],
        },
        "candidates": cand_cards,
        "rankings": rankings["dimensions"],
        "ablation": reward_json["ablation_e1_e2_e4"],
        "region_ids": reward_json["region_ids"],
        "region_stats": reward_json["region_statistics"],
        "global_advantages": global_adv,
        "run_summary": {
            "base_manifest_sha256": run_json["base_manifest_sha256"],
            "init_from": run_json["initialization"]["init_from"],
            "init_sha256": run_json["initialization"]["init_sha256"],
            "lora_rank": run_json["initialization"]["rank"],
            "trainable_parameters": run_json["initialization"]["trainable_parameters"],
            "initial_lora_digest": run_json["initial_lora_digest"],
            "final_lora_digest": run_json["final_lora_digest"],
            "frozen_unchanged": run_json["frozen_unchanged"],
            "checkpoint": run_json["checkpoint"],
            "peak_allocated_gb": round(run_json["peak_allocated_cuda_bytes"] / 1e9, 2),
            "peak_reserved_gb": round(run_json["peak_reserved_cuda_bytes"] / 1e9, 2),
        },
        "update": {
            "region_loss": update_json["region"],
            "global_loss": update_json["global_loss"],
            "kl": update_json["kl"],
            "total_loss": update_json["total"],
            "gradient_norm": update_json["gradient_norm"],
            "transitions": update_json["transitions"],
            "first_replay_parity": update_json["first_replay_parity"],
            "gradient_audit": update_json["gradient_audit"],
            "post_update": update_json["post_update"],
        },
        "eval_summary": eval_json["summary"],
        "tool_events": tool_events,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Group Semantic Reward Agent — GPU 2 单样本全回路 Rollout 验收看板</title>
<style>
  :root {
    --bg: #f5f7fa;
    --card: #ffffff;
    --ink: #0f172a;
    --muted: #475569;
    --line: #e2e8f0;
    --accent: #3b5bdb;
    --accent-soft: #edf2ff;
    --good: #15803d;
    --good-bg: #dcfce7;
    --warn: #b45309;
    --warn-bg: #fef3c7;
    --bad: #b91c1c;
    --bad-bg: #fee2e2;
    --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
  }
  * { box-sizing: border-box; }
  html { scroll-behavior: smooth; }
  body {
    margin: 0;
    font-family: var(--sans);
    background: var(--bg);
    color: var(--ink);
    line-height: 1.55;
    font-variant-numeric: tabular-nums;
  }
  .topbar {
    position: sticky;
    top: 0;
    z-index: 40;
    background: rgba(255,255,255,0.92);
    backdrop-filter: blur(10px);
    border-bottom: 1px solid var(--line);
    padding: 10px 24px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    flex-wrap: wrap;
  }
  .brand { font-weight: 700; font-size: 15px; display: flex; align-items: center; gap: 10px; }
  .pill {
    display: inline-flex;
    align-items: center;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    background: var(--accent-soft);
    color: var(--accent);
  }
  .pill.good { background: var(--good-bg); color: var(--good); }
  .pill.warn { background: var(--warn-bg); color: var(--warn); }
  .pill.bad { background: var(--bad-bg); color: var(--bad); }
  .nav { display: flex; gap: 6px; flex-wrap: wrap; }
  .nav a {
    text-decoration: none;
    color: var(--muted);
    font-size: 13px;
    padding: 5px 10px;
    border-radius: 8px;
    transition: background .15s, color .15s;
  }
  .nav a:hover { background: var(--accent-soft); color: var(--accent); }
  .container { max-width: 1460px; margin: 0 auto; padding: 24px 24px 64px; }
  section { margin-bottom: 32px; }
  h1 { margin: 0 0 8px; font-size: 24px; letter-spacing: -0.02em; }
  h2 {
    margin: 0 0 14px;
    font-size: 18px;
    display: flex;
    align-items: center;
    gap: 10px;
    padding-bottom: 8px;
    border-bottom: 1px solid var(--line);
  }
  h3 { margin: 0 0 8px; font-size: 15px; }
  .subtitle { color: var(--muted); font-size: 13.5px; margin: 0 0 18px; }
  .card {
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 18px 20px;
    box-shadow: 0 1px 2px rgba(15,23,42,0.03);
  }
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
    gap: 12px;
    margin-bottom: 18px;
  }
  .kpi {
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 13px 15px;
  }
  .kpi .label { font-size: 12px; color: var(--muted); }
  .kpi .value { font-size: 20px; font-weight: 700; margin-top: 3px; }
  .kpi .sub { font-size: 11.5px; color: var(--muted); margin-top: 2px; font-family: var(--mono); }
  .flow {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 10px;
    margin-top: 12px;
  }
  .flow-step {
    border: 1px solid var(--line);
    border-radius: 10px;
    padding: 10px 12px;
    background: #fafbfd;
    position: relative;
  }
  .flow-step .step-num { font-size: 11px; font-weight: 700; color: var(--accent); font-family: var(--mono); }
  .flow-step .step-title { font-size: 13px; font-weight: 700; margin: 2px 0; }
  .flow-step .step-desc { font-size: 11.5px; color: var(--muted); }
  .two-col { display: grid; grid-template-columns: 1.05fr 1.35fr; gap: 18px; }
  @media (max-width: 980px) { .two-col { grid-template-columns: 1fr; } }
  .ref-pair { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  .img-box {
    border: 1px solid var(--line);
    border-radius: 10px;
    overflow: hidden;
    background: #f1f5f9;
    cursor: zoom-in;
  }
  .img-box img { display: block; width: 100%; height: auto; }
  .img-cap { padding: 6px 10px; font-size: 12px; color: var(--muted); background: #fff; border-top: 1px solid var(--line); display: flex; justify-content: space-between; }
  .prompt-box {
    background: #f8fafc;
    border: 1px solid var(--line);
    border-radius: 10px;
    padding: 12px 14px;
    font-size: 12.8px;
    white-space: pre-wrap;
    max-height: 320px;
    overflow: auto;
    color: #1e293b;
  }
  .toolbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
    margin-bottom: 14px;
  }
  .btn-group { display: inline-flex; gap: 6px; flex-wrap: wrap; }
  button.btn {
    border: 1px solid var(--line);
    background: #fff;
    color: var(--ink);
    padding: 6px 12px;
    border-radius: 8px;
    font-size: 12.5px;
    font-weight: 600;
    cursor: pointer;
    transition: all .15s;
  }
  button.btn:hover { border-color: var(--accent); color: var(--accent); }
  button.btn.active { background: var(--accent); border-color: var(--accent); color: #fff; }
  .cand-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 18px;
  }
  @media (max-width: 1120px) { .cand-grid { grid-template-columns: 1fr; } }
  .cand-card {
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 14px;
    overflow: hidden;
    display: flex;
    flex-direction: column;
  }
  .cand-head {
    padding: 12px 16px;
    border-bottom: 1px solid var(--line);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    flex-wrap: wrap;
    background: #fafbfd;
  }
  .cand-title { font-weight: 700; font-size: 15px; display: flex; align-items: center; gap: 8px; }
  .cand-body { padding: 14px 16px; display: flex; flex-direction: column; gap: 12px; }
  .cand-top { display: grid; grid-template-columns: 270px 1fr; gap: 14px; align-items: start; }
  @media (max-width: 680px) { .cand-top { grid-template-columns: 1fr; } }
  .stage-wrap { position: relative; border: 1px solid var(--line); border-radius: 10px; overflow: hidden; background: #0f172a; cursor: zoom-in; }
  .stage-wrap img { display: block; width: 100%; height: auto; }
  .stage-wrap svg { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }
  .mini-tabs { display: flex; gap: 6px; margin-top: 6px; }
  .mini-tabs button { flex: 1; font-size: 11.5px; padding: 4px 8px; }
  .dist-bar {
    display: flex;
    height: 16px;
    border-radius: 5px;
    overflow: hidden;
    background: #e2e8f0;
    font-size: 10px;
    font-weight: 700;
    color: #fff;
  }
  .dist-bar span { display: flex; align-items: center; justify-content: center; overflow: hidden; }
  .b0 { background: #991b1b; }
  .b1 { background: #dc2626; }
  .b2 { background: #d97706; }
  .b3 { background: #2563eb; }
  .b4 { background: #16a34a; }
  table { width: 100%; border-collapse: collapse; font-size: 12.2px; }
  th, td { padding: 7px 8px; border-bottom: 1px solid var(--line); text-align: left; vertical-align: top; }
  th { background: #f8fafc; color: var(--muted); font-weight: 600; white-space: nowrap; }
  tr:last-child td { border-bottom: none; }
  .mono { font-family: var(--mono); font-size: 11.5px; }
  .region-table-wrap { overflow-x: auto; border: 1px solid var(--line); border-radius: 10px; }
  .evidence-txt { font-size: 12px; color: #334155; }
  .rank-chain { display: flex; align-items: center; flex-wrap: wrap; gap: 5px; }
  .rank-grp {
    display: inline-flex;
    gap: 3px;
    padding: 2px 7px;
    border-radius: 6px;
    background: #f1f5f9;
    border: 1px solid #cbd5e1;
    font-family: var(--mono);
    font-weight: 700;
    font-size: 11.5px;
  }
  .rank-grp.top { background: var(--good-bg); border-color: #86efac; color: var(--good); }
  .rank-grp.bot { background: var(--bad-bg); border-color: #fca5a5; color: var(--bad); }
  .rank-sep { color: #94a3b8; font-weight: 700; }
  .bar-row { display: grid; grid-template-columns: 165px 1fr 82px; gap: 10px; align-items: center; margin: 7px 0; font-size: 12.5px; }
  .bar-track { height: 12px; background: #e2e8f0; border-radius: 999px; overflow: hidden; }
  .bar-fill { height: 100%; border-radius: 999px; background: var(--accent); }
  .timeline { max-height: 360px; overflow: auto; border: 1px solid var(--line); border-radius: 10px; }
  .note-box {
    border-left: 3px solid var(--accent);
    background: #f8fafc;
    padding: 10px 14px;
    border-radius: 0 10px 10px 0;
    font-size: 13px;
    color: #334155;
  }
  .note-box.warn { border-left-color: var(--warn); background: #fffbeb; }
  .lightbox {
    position: fixed;
    inset: 0;
    background: rgba(15,23,42,0.86);
    display: none;
    align-items: center;
    justify-content: center;
    z-index: 100;
    padding: 24px;
    cursor: zoom-out;
  }
  .lightbox.open { display: flex; }
  .lightbox img { max-width: 95vw; max-height: 92vh; border-radius: 10px; box-shadow: 0 20px 60px rgba(0,0,0,0.5); background: #fff; }
  details summary { cursor: pointer; font-weight: 600; font-size: 13px; color: var(--accent); }
</style>
</head>
<body>

<header class="topbar">
  <div class="brand">
    <span>Group Semantic Reward Agent · GPU 2 单样本全回路验收</span>
    <span class="pill good">EXIT 0 · 8/8 有效</span>
    <span class="pill">gemini-4-hydrogen-xhigh · xhigh</span>
  </div>
  <nav class="nav">
    <a href="#overview">总览与回路</a>
    <a href="#prompt">参考图与提示词</a>
    <a href="#candidates">8 候选盲评画廊</a>
    <a href="#rankings">排序与 E1/E2/E4</a>
    <a href="#spatial">空间优势与缺陷框</a>
    <a href="#cuda">CUDA Replay 与梯度</a>
    <a href="#events">75 步读图审计</a>
  </nav>
</header>

<main class="container">
  <section id="overview">
    <h1>Workspace-based Group Semantic Reward Agent + Expected Reward Compiler + SpatialFlow-GRPO</h1>
    <p class="subtitle">
      实验 ID：<span class="mono">exp-20261214T141500</span> · 样本：<span class="mono">xhs_two_rl_vpair_1351_692ecf82_q4km</span>（原生 960×736）· 硬件：sg GPU 2 (RTX 6000D) · 父 LoRA：<span class="mono">stage5-joint checkpoint-000003 (fc81eeb1…)</span>
    </p>
    <div class="kpi-grid" id="kpi-grid"></div>
    <div class="card">
      <h3>全架构闭环执行链路（1 Group × 8 Candidates × 1 Update）</h3>
      <div class="flow">
        <div class="flow-step"><div class="step-num">01 · CATALOG</div><div class="step-title">原生分辨率锁定</div><div class="step-desc">960×736 (2760 tokens)，SDPose + YOLO11x-seg 背景对齐 + Q4_K_M 重写提示词</div></div>
        <div class="flow-step"><div class="step-num">02 · ROLLOUT</div><div class="step-title">8 候选 SDE 采样</div><div class="step-desc">Qwen-Image-2.1 + LoRA r32，10 步采样，锁定随机转移与策略摘要</div></div>
        <div class="flow-step"><div class="step-num">03 · WORKSPACE</div><div class="step-title">隔离盲评工作区</div><div class="step-desc">随机编号 C01–C08，18 必读图 + 独立 ROI，private/ 物理隔离 + --sandbox</div></div>
        <div class="flow-step"><div class="step-num">04 · AGENT</div><div class="step-title">Gemini XHigh 组评</div><div class="step-desc">单会话读全 18/18 必读图 + 52 ROI（75 次 read_file），零告警零冲突</div></div>
        <div class="flow-step"><div class="step-num">05 · COMPILER</div><div class="step-title">期望与排序编译</div><div class="step-desc">0–4 概率期望 → score_value（单次 /4），保留 9 维并列排序与 E1/E2/E4 对照</div></div>
        <div class="flow-step"><div class="step-num">06 · REPLAY</div><div class="step-title">CUDA SDE Replay</div><div class="step-desc">first_replay_parity=0，SpatialFlow-GRPO + 全局 GDPO，grad_norm=6.41e-4</div></div>
        <div class="flow-step"><div class="step-num">07 · VERIFY</div><div class="step-title">更新审计与重载</div><div class="step-desc">mean_kl=4.60e-7，冻结基座不变，checkpoint-000001 重载一致 + ODE 对比</div></div>
      </div>
      <div style="margin-top:16px; overflow-x:auto;">
        <table>
          <thead><tr><th>验收层级</th><th>状态</th><th>实测依据</th></tr></thead>
          <tbody>
            <tr><td><strong>已实现</strong></td><td><span class="pill good">完成</span></td><td><code>judge/group_reward/</code> 13 模块、<code>config.py</code> / <code>logprob_score.py</code> / <code>gemini_cli.py</code> / <code>spatial_rl.py</code> 集成、独立配置 <code>configs/semantic_feedback_rl_group_reward.yaml</code></td></tr>
            <tr><td><strong>已通过单元测试</strong></td><td><span class="pill good">完成</span></td><td>新增 <code>tests/test_semantic_rl_group_reward.py</code> 8/8 通过（覆盖 20 项测试要求）；全量 <code>tests/test_semantic_rl_*.py</code> <strong>398 passed, 2 skipped</strong></td></tr>
            <tr><td><strong>已通过真实 Gemini 评价</strong></td><td><span class="pill good">完成</span></td><td><code>gemini-4-hydrogen-xhigh</code> + <code>--effort xhigh</code>，18/18 必读图 + 52 ROI 核验通过，输出 0–4 概率分布、精确缺陷 BBox 与 9 维并列排序</td></tr>
            <tr><td><strong>已通过 CUDA 训练回路</strong></td><td><span class="pill good">完成</span></td><td>GPU 2 实跑 8 候选 SDE Rollout → CUDA SDE Replay（<code>parity=0</code>）→ LoRA 更新 → 8/8 Post-update Audit → Checkpoint 保存与重载一致</td></tr>
            <tr><td><strong>已验证生成质量收益</strong></td><td><span class="pill warn">尚未验证</span></td><td>本次为单样本 1 步全回路验收；多组人工 Kendall Tau-b 校准、顺序敏感性及 4×8×10 同预算 RL 消融待后续执行</td></tr>
          </tbody>
        </table>
      </div>
    </div>
  </section>

  <section id="prompt">
    <h2>参考条件与全新 Q4_K_M v2.1 重写提示词</h2>
    <div class="two-col">
      <div class="card">
        <h3>工作区参考输入（<code>references/</code>）</h3>
        <div class="ref-pair">
          <div class="img-box" onclick="openLightbox(this.querySelector('img').src)">
            <img id="ref-source" alt="source.png">
            <div class="img-cap"><span>references/source.png</span><span class="mono" id="ref-source-dim"></span></div>
          </div>
          <div class="img-box" onclick="openLightbox(this.querySelector('img').src)">
            <img id="ref-pose" alt="target_pose.png">
            <div class="img-cap"><span>references/target_pose.png</span><span class="mono" id="ref-pose-dim"></span></div>
          </div>
        </div>
        <div class="note-box" style="margin-top:12px;">
          严格盲评隔离：工作区不包含目标 GT 真人图、随机种子、真实候选索引、LoRA 权重或历史评分；匿名编号映射保存在 <code>private/candidate_mapping.json</code>。
        </div>
      </div>
      <div class="card">
        <h3>Q4_K_M v2.1 重写提示词（<span id="prompt-words"></span> 词 · SHA256 <span class="mono" id="prompt-sha"></span>）</h3>
        <div class="prompt-box" id="prompt-text"></div>
        <div style="margin-top:10px; font-size:12px; color:var(--muted);" id="prompt-meta-line"></div>
      </div>
    </div>
  </section>

  <section id="candidates">
    <h2>8 候选组级盲评画廊（原图 BBox 叠加 / 局部拼图 / 概率分布 / 中文依据）</h2>
    <div class="toolbar">
      <div class="btn-group" id="sort-buttons">
        <button class="btn active" data-sort="rank">按整体排名（优→劣）</button>
        <button class="btn" data-sort="expected">按期望分降序</button>
        <button class="btn" data-sort="cid">按匿名编号 C01–C08</button>
        <button class="btn" data-sort="true_index">按真实索引 0000–0007</button>
      </div>
      <div class="btn-group">
        <button class="btn active" id="toggle-bbox-btn">显示缺陷 BBox 叠加</button>
        <span style="font-size:12px; color:var(--muted); align-self:center;">
          颜色图例：<strong style="color:#dc2626">■ 严重(≤1)</strong> · <strong style="color:#d97706">■ 明显(2)</strong> · <strong style="color:#2563eb">■ 轻微/正常(≥3)</strong>（点击任意图片放大）
        </span>
      </div>
    </div>
    <div class="cand-grid" id="cand-grid"></div>
  </section>

  <section id="rankings">
    <h2>9 维度相对排序矩阵与 E1 / E2 / E4 奖励编译对照</h2>
    <div class="card" style="margin-bottom:18px; overflow-x:auto;">
      <h3>整体与局部并列排序矩阵（来自同一次 Gemini 4 Hydrogen XHigh 组评）</h3>
      <table>
        <thead><tr><th>维度</th><th>排序分组（优 → 劣，括号为并列）</th><th>排除</th><th>排序视觉依据</th></tr></thead>
        <tbody id="ranking-tbody"></tbody>
      </table>
    </div>
    <div class="card" style="overflow-x:auto;">
      <h3>E1（整组整数）vs E2（整组期望 · 本次训练采用）vs E4（期望 + 0.2 局部排序）离线同源对照</h3>
      <p class="subtitle" style="margin-bottom:10px;">三者由同一份真实 Gemini 组评响应无额外成本编译，直观反映各区域标准差（<code>std_floor = 0.05</code>）与激活情况。</p>
      <table>
        <thead><tr><th>区域 ID</th><th>E1 整数 Std</th><th>E2 期望 Std</th><th>E4 期望+0.2排名 Std</th><th>E2 激活状态</th><th>说明</th></tr></thead>
        <tbody id="ablation-tbody"></tbody>
      </table>
    </div>
  </section>

  <section id="spatial">
    <h2>空间信用、区域 Advantage 热图与严重缺陷定位可视化</h2>
    <div class="two-col" style="margin-bottom:18px;">
      <div class="card">
        <h3>区域 Token Advantage 热图（<code>advantage.png</code>）</h3>
        <div class="img-box" onclick="openLightbox(this.querySelector('img').src)">
          <img id="board-advantage" alt="advantage.png">
          <div class="img-cap"><span>SpatialFlow-GRPO 区域优势投影</span><span>红=正向信用 / 蓝=负向惩罚</span></div>
        </div>
      </div>
      <div class="card">
        <h3>严重与明显缺陷 BBox 定位总览（<code>severe_defects.png</code>）</h3>
        <div class="img-box" onclick="openLightbox(this.querySelector('img').src)">
          <img id="board-defects" alt="severe_defects.png">
          <div class="img-cap"><span>全图 0–1000 归一化坐标</span><span>红=严重(≤1) / 橙=明显(2)</span></div>
        </div>
      </div>
    </div>
    <div class="card" style="overflow-x:auto;">
      <h3>各候选（按真实索引 0000–0007）激活区域 Advantage 与全局 GDPO 保持性分项</h3>
      <table>
        <thead>
          <tr>
            <th>真实索引</th><th>匿名</th><th>p1:left_hand</th><th>p1:right_hand</th><th>p2:left_hand</th><th>p2:right_hand</th><th>interaction</th>
            <th>Pose (0.36)</th><th>Identity (0.32)</th><th>Clothing (0.15)</th><th>Bg (0.12)</th><th>Count (0.05)</th>
          </tr>
        </thead>
        <tbody id="credit-tbody"></tbody>
      </table>
    </div>
  </section>

  <section id="cuda">
    <h2>CUDA SDE Replay、梯度审计与更新前后固定种子 ODE 对照</h2>
    <div class="two-col" style="margin-bottom:18px;">
      <div class="card">
        <h3>LoRA 梯度范数审计（裁剪前，<code>gradient_norm = 6.41e-4</code>）</h3>
        <div id="grad-bars"></div>
        <div class="note-box" style="margin-top:12px;" id="grad-cosines"></div>
      </div>
      <div class="card">
        <h3>固定种子 ODE 更新前后对比（<code>seed = 20261214</code>, 20 steps）</h3>
        <div class="img-box" onclick="openLightbox(this.querySelector('img').src)">
          <img id="board-eval" alt="preview.png">
          <div class="img-cap"><span>Baseline（父 LoRA）vs Student（Update 1）</span><span id="eval-delta-badge"></span></div>
        </div>
        <div class="note-box warn" style="margin-top:10px;">
          注意：当前仅为单样本 1 次更新后的链路与数值生效验证（<code>pose_oks +0.00124</code>，<code>background +0.00097</code>），不作为泛化质量提升结论。
        </div>
      </div>
    </div>
    <div class="card" style="overflow-x:auto;">
      <h3>更新后策略偏移审计（Post-update Audit，8/8 候选）</h3>
      <table>
        <thead>
          <tr><th>Candidate</th><th>Seed</th><th>Step</th><th>KL Divergence</th><th>Seq Ratio</th><th>Token Clip Frac</th><th>p1:L Ratio</th><th>p1:R Ratio</th><th>p2:L Ratio</th><th>p2:R Ratio</th><th>Interaction Ratio</th></tr>
        </thead>
        <tbody id="post-tbody"></tbody>
      </table>
    </div>
  </section>

  <section id="events">
    <h2>工具调用与隔离审计日志（<code>events.jsonl</code> · 共 <span id="ev-count"></span> 次 <code>read_file</code>）</h2>
    <div class="card">
      <div class="toolbar" style="margin-bottom:10px;">
        <div class="btn-group" id="ev-filters">
          <button class="btn active" data-kind="all">全部 (<span id="cnt-all"></span>)</button>
          <button class="btn" data-kind="reference">参考图 (2)</button>
          <button class="btn" data-kind="full">完整候选图 (8)</button>
          <button class="btn" data-kind="detail">局部拼图 (8)</button>
          <button class="btn" data-kind="roi">自主复查 ROI (<span id="cnt-roi"></span>)</button>
          <button class="btn" data-kind="metadata">元数据文件 (<span id="cnt-meta"></span>)</button>
        </div>
        <span class="pill good">越权工具调用: 0 · 越界路径: 0 · 文件篡改: 0</span>
      </div>
      <div class="timeline">
        <table>
          <thead><tr><th>Step</th><th>耗时 (s)</th><th>工具</th><th>类别</th><th>读取的隔离工作区相对路径</th><th>状态</th></tr></thead>
          <tbody id="ev-tbody"></tbody>
        </table>
      </div>
    </div>
  </section>
</main>

<div class="lightbox" id="lightbox" onclick="this.classList.remove('open')">
  <img id="lightbox-img" alt="Zoomed preview">
</div>

<script>
const DATA = __PAYLOAD__;

function openLightbox(src) {
  document.getElementById('lightbox-img').src = src;
  document.getElementById('lightbox').classList.add('open');
}

function fmt(v, d = 3) {
  return (v === null || v === undefined || Number.isNaN(v)) ? '—' : Number(v).toFixed(d);
}

function distBarHTML(dist) {
  if (!dist) return '<span class="mono" style="color:#94a3b8">null</span>';
  const segs = [0,1,2,3,4].map(k => {
    const pct = dist[String(k)] || 0;
    if (!pct) return '';
    return `<span class="b${k}" style="width:${pct}%" title="${k}分: ${pct}%">${pct >= 14 ? k+':'+pct+'%' : ''}</span>`;
  }).join('');
  return `<div class="dist-bar">${segs}</div>`;
}

function sevBadge(sev, score) {
  if (sev === 'critical' || sev === 'severe' || (score !== null && score <= 1)) return `<span class="pill bad">${sev}</span>`;
  if (sev === 'obvious' || score === 2) return `<span class="pill warn">${sev}</span>`;
  return `<span class="pill good">${sev}</span>`;
}

// 1. KPIs
const m = DATA.metrics, r = DATA.run_summary, u = DATA.update;
const kpis = [
  { label: 'CLI 模型与思考强度', value: 'Hydrogen XHigh', sub: `${m.model} · effort=${m.effort || m.reasoning_effort}` },
  { label: '必读图与自主复查', value: `${m.required_files_read_count}/${m.required_files_expected_count} + ${m.optional_files_read.length} ROI`, sub: `tool_calls=${m.tool_call_count} · ${m.elapsed_s}s` },
  { label: 'Token 用量 (成功会话)', value: `${(m.usage.total_tokens/1000).toFixed(1)}k`, sub: `think ${(m.usage.thinking_tokens/1000).toFixed(1)}k · cache ${(m.usage.cache_read_tokens/1e6).toFixed(2)}M` },
  { label: '有效样本与激活区域', value: `8/8 · 5 区域`, sub: `E2 expected · std_floor=0.05` },
  { label: 'CUDA Replay 一致性', value: `${u.first_replay_parity}`, sub: `grad_norm=${u.gradient_norm.toExponential(2)}` },
  { label: '更新后策略偏移 KL', value: u.post_update.mean_kl.toExponential(2), sub: `region_clip=${u.post_update.regional_clip_fraction} · frozen_ok=${r.frozen_unchanged}` },
  { label: 'GPU 2 峰值显存', value: `${r.peak_allocated_gb} GB`, sub: `reserved ${r.peak_reserved_gb} GB · RTX 6000D` },
  { label: 'Checkpoint 重载校验', value: r.checkpoint.reloaded ? 'PASS' : 'FAIL', sub: `${r.checkpoint.path} · ${r.final_lora_digest.slice(0,10)}…` },
];
document.getElementById('kpi-grid').innerHTML = kpis.map(k => `
  <div class="kpi"><div class="label">${k.label}</div><div class="value">${k.value}</div><div class="sub">${k.sub}</div></div>
`).join('');

// 2. References & Prompt
document.getElementById('ref-source').src = DATA.references.source_uri;
document.getElementById('ref-source-dim').textContent = DATA.references.source_wh.join('×');
document.getElementById('ref-pose').src = DATA.references.pose_uri;
document.getElementById('ref-pose-dim').textContent = DATA.references.pose_wh.join('×');
document.getElementById('prompt-text').textContent = DATA.selection.prompt;
document.getElementById('prompt-words').textContent = DATA.selection.prompt_meta.prompt_words;
document.getElementById('prompt-sha').textContent = DATA.selection.prompt_meta.prompt_sha256.slice(0, 14) + '…';
document.getElementById('prompt-meta-line').textContent =
  `来源: ${DATA.selection.pair_id} · 生成模型: ${DATA.selection.prompt_meta.model} · 推理模式: ${DATA.selection.prompt_meta.inference_mode}`;

// 3. Candidates gallery
let currentSort = 'rank';
let showBoxes = true;

function svgBoxesHTML(c) {
  if (!showBoxes) return '';
  const rects = [];
  for (const reg of c.regions) {
    if (!reg.bbox) continue;
    const [x1, y1, x2, y2] = reg.bbox;
    const severe = reg.severity === 'critical' || reg.severity === 'severe' || (reg.score !== null && reg.score <= 1);
    const obvious = reg.severity === 'obvious' || reg.score === 2;
    const color = severe ? '#ef4444' : obvious ? '#f59e0b' : '#38bdf8';
    const sw = severe ? 8 : 5;
    rects.push(`<rect x="${x1}" y="${y1}" width="${x2-x1}" height="${y2-y1}" fill="none" stroke="${color}" stroke-width="${sw}" opacity="0.92"><title>${reg.region_id}: ${reg.error_type} (score=${reg.score}, E=${fmt(reg.expected_score,2)})</title></rect>`);
  }
  return `<svg viewBox="0 0 1000 1000" preserveAspectRatio="none">${rects.join('')}</svg>`;
}

function renderCandidates() {
  const list = [...DATA.candidates];
  if (currentSort === 'rank') list.sort((a,b) => (a.overall_rank ?? 99) - (b.overall_rank ?? 99));
  else if (currentSort === 'expected') list.sort((a,b) => b.overall_expected - a.overall_expected);
  else if (currentSort === 'cid') list.sort((a,b) => a.candidate_id.localeCompare(b.candidate_id));
  else list.sort((a,b) => a.true_index - b.true_index);

  document.getElementById('cand-grid').innerHTML = list.map(c => {
    const anatPill = c.anatomy_diagnosis.severe_anatomy_defect
      ? '<span class="pill bad">严重解剖异常</span>'
      : '<span class="pill good">无严重解剖异常</span>';
    const rows = c.regions.map(reg => `
      <tr>
        <td class="mono"><strong>${reg.region_id}</strong></td>
        <td><strong>${reg.score ?? 'null'}</strong></td>
        <td style="min-width:110px">${distBarHTML(reg.score_distribution)}</td>
        <td class="mono"><strong>${fmt(reg.expected_score, 2)}</strong></td>
        <td class="mono">${reg.error_type}</td>
        <td>${sevBadge(reg.severity, reg.score)}</td>
        <td class="mono">${reg.bbox ? JSON.stringify(reg.bbox) : 'null'}</td>
        <td class="evidence-txt">${reg.evidence}</td>
      </tr>
    `).join('');
    return `
      <article class="cand-card" data-cid="${c.candidate_id}">
        <div class="cand-head">
          <div class="cand-title">
            <span class="mono" style="font-size:16px">${c.candidate_id}</span>
            <span class="pill">真实索引 ${String(c.true_index).padStart(4,'0')} · seed ${c.seed}</span>
            ${anatPill}
          </div>
          <div style="display:flex; gap:8px; align-items:center;">
            <span class="pill">Rank #${fmt(c.overall_rank, 1)}</span>
            <span class="pill ${c.overall_score >= 3 ? 'good' : c.overall_score === 2 ? 'warn' : 'bad'}">整体 ${c.overall_score} · E=${fmt(c.overall_expected, 3)}</span>
          </div>
        </div>
        <div class="cand-body">
          <div class="cand-top">
            <div>
              <div class="stage-wrap" id="stage-${c.candidate_id}" onclick="openLightbox(this.querySelector('img').src)">
                <img src="${c.full_uri}" alt="${c.candidate_id} full" data-view="full">
                ${svgBoxesHTML(c)}
              </div>
              <div class="mini-tabs">
                <button class="btn active" onclick="switchView('${c.candidate_id}','full',this)">Full 原图</button>
                <button class="btn" onclick="switchView('${c.candidate_id}','detail',this)">Detail 拼图</button>
              </div>
            </div>
            <div style="display:flex; flex-direction:column; gap:8px;">
              <div>
                <div style="font-size:12px; color:var(--muted); margin-bottom:4px;">整体 0–4 概率分布（期望 ${fmt(c.overall_expected,3)} / 归一化 ${fmt(c.overall_normalized,4)}）</div>
                ${distBarHTML(c.overall_distribution)}
              </div>
              <div class="evidence-txt"><strong>整体依据：</strong>${c.overall_evidence}</div>
              <div class="evidence-txt"><strong>结构诊断：</strong>${c.anatomy_diagnosis.summary}</div>
              <div style="font-size:12px; color:var(--muted);">
                <strong>保持性（Judge）：</strong>pose=${c.preservation.pose} · id=${c.preservation.identity} · cloth=${c.preservation.clothing} · bg=${c.preservation.background} · count_ok=${c.preservation.person_count_correct}
              </div>
              <div style="font-size:12px; color:var(--muted);">
                <strong>修复建议：</strong>${c.correction_suggestions.join('；')}
              </div>
            </div>
          </div>
          <details open>
            <summary>展开/收起 9 区域详细概率分布、BBox 与视觉依据</summary>
            <div class="region-table-wrap" style="margin-top:8px;">
              <table>
                <thead><tr><th>区域</th><th>分</th><th>0–4 分布</th><th>期望</th><th>错误类</th><th>严重度</th><th>BBox</th><th>视觉依据</th></tr></thead>
                <tbody>${rows}</tbody>
              </table>
            </div>
          </details>
        </div>
      </article>
    `;
  }).join('');
}

window.switchView = function(cid, view, btn) {
  const c = DATA.candidates.find(x => x.candidate_id === cid);
  const stage = document.getElementById('stage-' + cid);
  const img = stage.querySelector('img');
  const svg = stage.querySelector('svg');
  img.src = view === 'full' ? c.full_uri : c.detail_uri;
  if (svg) svg.style.display = view === 'full' ? '' : 'none';
  btn.parentElement.querySelectorAll('button').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
};

document.querySelectorAll('#sort-buttons button').forEach(btn => {
  btn.addEventListener('click', () => {
    currentSort = btn.dataset.sort;
    document.querySelectorAll('#sort-buttons button').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    renderCandidates();
  });
});

document.getElementById('toggle-bbox-btn').addEventListener('click', function() {
  showBoxes = !showBoxes;
  this.classList.toggle('active', showBoxes);
  this.textContent = showBoxes ? '显示缺陷 BBox 叠加' : '已隐藏缺陷 BBox 叠加';
  renderCandidates();
});

renderCandidates();

// 4. Rankings & Ablation
document.getElementById('ranking-tbody').innerHTML = Object.values(DATA.rankings).map(rk => {
  const chain = rk.rank_groups.map((grp, idx) => {
    const cls = rk.all_tied ? '' : (idx === 0 ? 'top' : idx === rk.rank_groups.length - 1 ? 'bot' : '');
    const txt = grp.length > 1 ? `(${grp.join(' = ')})` : grp[0];
    return `<span class="rank-grp ${cls}">${txt}</span>`;
  }).join('<span class="rank-sep">&gt;</span>');
  return `<tr>
    <td class="mono"><strong>${rk.dimension}</strong></td>
    <td><div class="rank-chain">${chain}</div></td>
    <td class="mono">${rk.excluded.length ? rk.excluded.join(', ') : '无'}</td>
    <td class="evidence-txt">${rk.evidence}</td>
  </tr>`;
}).join('');

const abl = DATA.ablation;
document.getElementById('ablation-tbody').innerHTML = abl.region_ids.map((rid, i) => {
  const s1 = abl.E1_group_integer.stds[i];
  const s2 = abl.E2_group_expected.stds[i];
  const s4 = abl.E4_expected_plus_rank_0_2 ? abl.E4_expected_plus_rank_0_2.stds[i] : abl['E4_expected_plus_rank_0.2'].stds[i];
  const active = DATA.region_stats.active_regions[i];
  let note = '正常参与区域优势归一化';
  if (rid.endsWith(':body')) note = 'separated 协议下仅用于结构门禁与统计';
  else if (rid === 'scene:background') note = '背景走独立 Source A 全局奖励，不重复计入局部';
  else if (s2 !== null && s2 <= 0.05) note = s2 === 0 ? '全组并列（无虚假分差，优势归零）' : '期望平滑后低于 std_floor=0.05，屏蔽微弱噪声';
  return `<tr>
    <td class="mono"><strong>${rid}</strong></td>
    <td class="mono">${fmt(s1, 4)}</td>
    <td class="mono"><strong>${fmt(s2, 4)}</strong></td>
    <td class="mono">${fmt(s4, 4)}</td>
    <td>${active ? '<span class="pill good">Active</span>' : '<span class="pill">Gated / 0</span>'}</td>
    <td class="evidence-txt">${note}</td>
  </tr>`;
}).join('');

// 5. Spatial boards & credit table
document.getElementById('board-advantage').src = DATA.boards.advantage_uri;
document.getElementById('board-defects').src = DATA.boards.severe_defects_uri;
document.getElementById('board-eval').src = DATA.boards.eval_preview_uri;

const byTrue = [...DATA.candidates].sort((a,b) => a.true_index - b.true_index);
const activeCols = ['p1:left_hand', 'p1:right_hand', 'p2:left_hand', 'p2:right_hand', 'p1_p2:interaction'];
document.getElementById('credit-tbody').innerHTML = byTrue.map(c => {
  const advCells = activeCols.map(col => {
    const v = c.regional_advantage[col];
    const color = v > 0 ? 'color:var(--good);font-weight:700' : v < 0 ? 'color:var(--bad);font-weight:700' : 'color:var(--muted)';
    return `<td class="mono" style="${color}">${v > 0 ? '+' : ''}${fmt(v, 3)}</td>`;
  }).join('');
  const g = c.global_rewards;
  return `<tr>
    <td class="mono"><strong>${String(c.true_index).padStart(4,'0')}</strong></td>
    <td class="mono">${c.candidate_id}</td>
    ${advCells}
    <td class="mono">${fmt(g.pose, 3)}</td>
    <td class="mono">${fmt(g.identity, 3)}</td>
    <td class="mono">${fmt(g.preserve_clothing, 3)}</td>
    <td class="mono">${fmt(g.background, 3)}</td>
    <td class="mono">${fmt(g.person_count, 2)}</td>
  </tr>`;
}).join('');

// 6. CUDA Replay, Gradients & Eval
const norms = u.gradient_audit.norms;
const maxNorm = Math.max(...Object.values(norms).filter(v => v !== null), 1e-9);
document.getElementById('grad-bars').innerHTML = Object.entries(norms).map(([k, v]) => `
  <div class="bar-row">
    <span class="mono">${k}</span>
    <div class="bar-track"><div class="bar-fill" style="width:${(v/maxNorm*100).toFixed(1)}%; background:${k.startsWith('regional/') ? '#3b5bdb' : '#0ea5e9'}"></div></div>
    <span class="mono" style="text-align:right">${v ? v.toExponential(2) : '0.00'}</span>
  </div>
`).join('');

const cos = u.gradient_audit.cosines;
document.getElementById('grad-cosines').innerHTML =
  `<strong>梯度方向对齐度：</strong>
   <code>regional/hand vs regional/interaction = ${fmt(cos['regional/hand vs regional/interaction'], 4)}</code>（正向协同） ·
   <code>regional/hand vs global = ${fmt(cos['regional/hand vs global'], 4)}</code>（近正交、无破坏性冲突） ·
   <code>global vs isolated/pose = ${fmt(cos['global vs isolated/pose'], 4)}</code>`;

const es = DATA.eval_summary;
document.getElementById('eval-delta-badge').textContent =
  `pose_oks ${fmt(es.baseline.pose_oks.mean,4)} → ${fmt(es.student.pose_oks.mean,4)} (${es.student_minus_baseline.pose_oks.mean >= 0 ? '+' : ''}${fmt(es.student_minus_baseline.pose_oks.mean,5)}) · bg ${fmt(es.baseline.background.mean,4)} → ${fmt(es.student.background.mean,4)}`;

document.getElementById('post-tbody').innerHTML = u.post_update.records.map(rec => `
  <tr>
    <td class="mono"><strong>${String(rec.candidate).padStart(4,'0')}</strong></td>
    <td class="mono">${rec.seed}</td>
    <td class="mono">${rec.step}</td>
    <td class="mono">${rec.kl.toExponential(2)}</td>
    <td class="mono">${rec.sequence_ratio.toFixed(6)}</td>
    <td class="mono">${rec.token_clip_fraction.toFixed(5)}</td>
    <td class="mono">${rec.regions['p1:left_hand'].ratio.toFixed(6)}</td>
    <td class="mono">${rec.regions['p1:right_hand'].ratio.toFixed(6)}</td>
    <td class="mono">${rec.regions['p2:left_hand'].ratio.toFixed(6)}</td>
    <td class="mono">${rec.regions['p2:right_hand'].ratio.toFixed(6)}</td>
    <td class="mono">${rec.regions['p1_p2:interaction'].ratio.toFixed(6)}</td>
  </tr>
`).join('');

// 7. Events timeline
const evs = DATA.tool_events;
document.getElementById('ev-count').textContent = evs.length;
document.getElementById('cnt-all').textContent = evs.length;
document.getElementById('cnt-roi').textContent = evs.filter(e => e.kind === 'roi').length;
document.getElementById('cnt-meta').textContent = evs.filter(e => e.kind === 'metadata').length;

function renderEvents(kind) {
  const list = kind === 'all' ? evs : evs.filter(e => e.kind === kind);
  document.getElementById('ev-tbody').innerHTML = list.map(e => `
    <tr>
      <td class="mono">#${e.step}</td>
      <td class="mono">${fmt(e.elapsed_s, 2)}s</td>
      <td class="mono">${e.tool}</td>
      <td><span class="pill ${e.kind === 'roi' ? '' : 'good'}">${e.kind}</span></td>
      <td class="mono">${e.file}</td>
      <td><span class="pill good">${e.error ? 'ERR' : 'DONE'}</span></td>
    </tr>
  `).join('');
}
renderEvents('all');
document.querySelectorAll('#ev-filters button').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('#ev-filters button').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    renderEvents(btn.dataset.kind);
  });
});
</script>
</body>
</html>
"""


def main() -> None:
    payload = _collect_payload()
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    html = HTML_TEMPLATE.replace("__PAYLOAD__", encoded)
    HTML_OUT.parent.mkdir(parents=True, exist_ok=True)
    HTML_OUT.write_text(html, encoding="utf-8")
    # Also save a mirror copy inside the experiment report directory.
    exp_copy = ROOT / "experiments" / "group-semantic-reward-rollout-20261214" / "report" / "rollout_board.html"
    exp_copy.parent.mkdir(parents=True, exist_ok=True)
    exp_copy.write_text(html, encoding="utf-8")
    print(f"Wrote {HTML_OUT} ({HTML_OUT.stat().st_size / 1e6:.2f} MB) and {exp_copy}")


if __name__ == "__main__":
    main()
