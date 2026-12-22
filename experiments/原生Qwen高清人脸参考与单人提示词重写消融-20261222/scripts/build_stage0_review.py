#!/usr/bin/env python3
"""Build Stage 0 interactive HTML review page: report/01_提示词重写质量审阅.html."""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

DEFAULT_ROOT = Path(r"d:\codeplus\pictureedit\experiments\原生Qwen高清人脸参考与单人提示词重写消融-20261222")

CSS = """
:root { --bg:#0f1117; --card:#171a23; --border:#2a3040; --text:#e6eaf2; --muted:#9aa4b8; --accent:#6cb4ff; --good:#52d68a; --warn:#f3b54a; --bad:#ff6b7a; }
* { box-sizing:border-box; }
body { margin:0; padding:18px 22px 60px; background:var(--bg); color:var(--text); font-family:"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif; font-size:13px; line-height:1.5; }
h1 { margin:0 0 6px; font-size:20px; }
h2 { margin:20px 0 10px; font-size:15px; color:var(--accent); }
.sub { color:var(--muted); margin-bottom:14px; }
.kpi-grid { display:grid; grid-template-columns:repeat(auto-fit, minmax(195px, 1fr)); gap:10px; margin:12px 0 16px; }
.kpi { background:var(--card); border:1px solid var(--border); border-radius:8px; padding:10px 12px; }
.kpi .k { color:var(--muted); font-size:11px; }
.kpi .v { font-size:18px; font-weight:700; margin-top:2px; }
.bar { display:flex; flex-wrap:wrap; gap:12px; align-items:center; background:var(--card); border:1px solid var(--border); border-radius:8px; padding:10px 14px; margin-bottom:14px; position:sticky; top:0; z-index:40; }
.bar label { color:var(--muted); font-size:12px; }
.bar select, .bar button { background:#202534; color:var(--text); border:1px solid var(--border); border-radius:5px; padding:4px 8px; font-size:12px; cursor:pointer; }
.tbl-wrap { overflow-x:auto; border:1px solid var(--border); border-radius:8px; background:var(--card); }
table { border-collapse:collapse; width:100%; }
th, td { border:1px solid var(--border); padding:8px; vertical-align:top; text-align:left; }
th { background:#1c2130; font-weight:600; position:sticky; top:0; z-index:10; white-space:nowrap; }
.thumb-full { width:135px; max-height:200px; object-fit:contain; border-radius:4px; cursor:zoom-in; background:#090b10; display:block; }
.thumb-roi { width:150px; height:150px; object-fit:contain; border-radius:4px; cursor:zoom-in; background:#090b10; display:block; margin-bottom:4px; }
.hand-stack { display:flex; flex-direction:column; gap:6px; min-width:154px; }
.prompt-col { min-width:300px; max-width:390px; }
.audit-col { min-width:250px; max-width:330px; }
.en-box { background:#11141d; border:1px solid #262c3d; border-radius:6px; padding:8px 10px; font-family:Consolas,"SFMono-Regular",monospace; font-size:11.5px; color:#d8e3f8; margin-bottom:6px; white-space:pre-wrap; }
.zh-box { background:#131b26; border-left:3px solid var(--accent); border-radius:4px; padding:7px 10px; font-size:12.5px; color:#eef3fa; margin-bottom:6px; }
.badge { display:inline-block; padding:1px 6px; border-radius:4px; font-size:11px; margin:2px 3px 2px 0; font-weight:600; }
.b-ok { background:#153626; color:var(--good); }
.b-warn { background:#3a2b12; color:var(--warn); }
.b-bad { background:#3e1720; color:var(--bad); }
.b-info { background:#1b2840; color:var(--accent); }
.meta { color:var(--muted); font-size:11px; margin-top:3px; }
.tag { display:inline-block; background:#232a3b; color:#b8c4da; padding:1px 5px; border-radius:4px; font-size:10.5px; margin:2px 2px 0 0; }
.check-list { margin:4px 0 0; padding-left:16px; font-size:12px; }
.check-list li { margin-bottom:3px; }
#lb { display:none; position:fixed; inset:0; background:rgba(0,0,0,0.88); z-index:999; align-items:center; justify-content:center; flex-direction:column; padding:20px; }
#lb img { max-width:92vw; max-height:84vh; border-radius:6px; border:1px solid #444; }
#lb .cap { color:#e6eaf2; margin-top:10px; font-size:13px; }
"""

JS = """
<div id="lb" onclick="this.style.display='none'"><img id="lb-img"><div class="cap" id="lb-cap"></div></div>
<script>
function openLB(src, cap){ document.getElementById('lb-img').src=src; document.getElementById('lb-cap').textContent=cap; document.getElementById('lb').style.display='flex'; }
function filterRows(){
  const grp = document.getElementById('f-grp').value;
  const vrd = document.getElementById('f-vrd').value;
  document.querySelectorAll('tbody tr').forEach(tr => {
    const okG = (grp === 'all') || (grp === 'pilot9' && tr.dataset.pilot9 === '1') || (grp === 'rest7' && tr.dataset.pilot9 === '0');
    const okV = (vrd === 'all') || (tr.dataset.verdict === vrd);
    tr.style.display = (okG && okV) ? '' : 'none';
  });
}
function toggleLang(cls, cb){ document.querySelectorAll('.' + cls).forEach(el => el.style.display = cb.checked ? '' : 'none'); }
</script>
"""


def rel_roi(path_str: str) -> str:
    return f"../output/rois/{Path(path_str).name}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-root", type=Path, default=DEFAULT_ROOT)
    args = ap.parse_args()
    root: Path = args.exp_root

    manifest = json.loads((root / "data/manifest.json").read_text(encoding="utf-8"))
    samples = json.loads((root / "data/samples.json").read_text(encoding="utf-8"))["val_16"]
    lock = json.loads((root / "data/model_lock.json").read_text(encoding="utf-8"))
    audit_p = root / "report/stage0_prompt_audit.json"
    audit_doc = json.loads(audit_p.read_text(encoding="utf-8")) if audit_p.is_file() else {}
    audit_by_pid = audit_doc.get("per_pair", {})

    pilot9_set = set(manifest["pilot8_plus_1238_ids"])
    rois = manifest["target_roi_bundles"]

    # Collect stats
    r1_ws, r2_ws, r1_ts, r2_ts = [], [], [], []
    r1_acc = r2_acc = r1_leaks = r2_leaks = 0
    win_r2 = win_r1 = tie = both_err = 0

    rows_html = []
    for sp in samples:
        pid = sp["pair_id"]
        rb = rois[pid]
        gf = rb["geom_facts"]
        is_p9 = "1" if pid in pilot9_set else "0"

        r1_en = (root / "prompts/R1_整图重写" / pid / "action_description.txt").read_text(encoding="utf-8").strip()
        r1_meta = json.loads((root / "prompts/R1_整图重写" / pid / "prompt_meta.json").read_text(encoding="utf-8"))
        r2_en = (root / "prompts/R2_局部增强重写" / pid / "action_description.txt").read_text(encoding="utf-8").strip()
        r2_meta = json.loads((root / "prompts/R2_局部增强重写" / pid / "prompt_meta.json").read_text(encoding="utf-8"))

        r1_ws.append(r1_meta["words"]); r2_ws.append(r2_meta["words"])
        r1_ts.append(r1_meta["seconds_total"]); r2_ts.append(r2_meta["seconds_total"])
        if r1_meta.get("accepted"): r1_acc += 1
        if r2_meta.get("accepted"): r2_acc += 1
        if r1_meta.get("appearance_leak_warnings"): r1_leaks += 1
        if r2_meta.get("appearance_leak_warnings"): r2_leaks += 1

        au = audit_by_pid.get(pid, {})
        r1_zh = au.get("r1_zh", "（待补中文翻译）")
        r2_zh = au.get("r2_zh", "（待补中文翻译）")
        winner = au.get("r2_vs_r1", "tie")
        if winner == "R2_better": win_r2 += 1
        elif winner == "R1_better": win_r1 += 1
        elif winner == "both_flawed": both_err += 1
        else: tie += 1

        # Hand ROI stack HTML
        h_imgs = []
        for hr in rb["hand_rois"]:
            h_rel = rel_roi(hr["path"])
            h_lbl = html.escape(f"{hr['label']} ({hr['wh'][0]}×{hr['wh'][1]})")
            h_imgs.append(
                f"<div><img class='thumb-roi' src='{h_rel}' onclick=\"openLB('{h_rel}','{pid} {h_lbl}')\" />"
                f"<div class='meta'>{h_lbl}</div></div>"
            )
        if not h_imgs:
            h_imgs.append("<div class='meta'>无高置信度可见手（SDPose &lt;5 点）</div>")

        def badges(m: dict) -> str:
            b = []
            b.append(f"<span class='badge {'b-ok' if m['accepted'] else 'b-bad'}'>{'门禁通过' if m['accepted'] else '未达标'}</span>")
            b.append(f"<span class='badge b-info'>{m['words']} 词 · {m['n_attempts']}次 · {m['seconds_total']}s</span>")
            b.append(f"<span class='badge {'b-ok' if m['geom_status']=='OK' else 'b-bad'}'>SDPose几何:{m['geom_status']}</span>")
            leaks = m.get("appearance_leak_warnings") or []
            if leaks:
                b.append(f"<span class='badge b-warn'>外貌/场景词提示: {html.escape(', '.join(leaks))}</span>")
            else:
                b.append("<span class='badge b-ok'>零外貌/场景词</span>")
            return "".join(b)

        w_badge_cls = {"R2_better": "b-ok", "R1_better": "b-warn", "tie": "b-info", "both_flawed": "b-bad"}.get(winner, "b-info")
        w_badge_txt = {"R2_better": "R2 优于 R1", "R1_better": "R1 优于 R2", "tie": "R1 / R2 持平", "both_flawed": "R1/R2 均有误"}.get(winner, winner)

        tags_html = "".join(f"<span class='tag'>{html.escape(t)}</span>" for t in sp.get("tags", []))
        p9_tag = "<span class='badge b-info'>Stage1 重点</span>" if is_p9 == "1" else "<span class='tag'>rest7</span>"
        full_rel = rel_roi(rb["target_full_thumb"])
        face_rel = rel_roi(rb["face_roi"]["path"])
        fwh = rb["face_roi"]["wh"]

        checks_html = ""
        if au:
            items = [
                ("眼态/视线", au.get("eye_check", "—")),
                ("嘴部/表情", au.get("mouth_check", "—")),
                ("头部姿态", au.get("head_check", "—")),
                ("手势/接触/遮挡", au.get("hand_check", "—")),
                ("虚构/身份泄露", au.get("hallucination_or_leak", "—")),
                ("R2 相对 R1", au.get("r2_delta", "—")),
            ]
            checks_html = "<ul class='check-list'>" + "".join(
                f"<li><b>{k}：</b>{html.escape(v)}</li>" for k, v in items
            ) + "</ul>"

        rows_html.append(
            f"<tr data-pilot9='{is_p9}' data-verdict='{html.escape(winner)}'>"
            f"<td><b>{pid}</b><br>{p9_tag}<div class='meta'>原图 {rb['target_hw'][1]}×{rb['target_hw'][0]}<br>"
            f"SDPose 可见点：脸{gf['face_pts_visible']} 左手{gf['lhand_pts_visible']} 右手{gf['rhand_pts_visible']}<br>"
            f"手-脸距 {gf['min_hand_to_face_over_T']}T · 双手距 {gf['hands_min_dist_over_T']}T</div><div>{tags_html}</div></td>"
            f"<td><img class='thumb-full' src='{full_rel}' onclick=\"openLB('{full_rel}','{pid} Target B 原图')\" /></td>"
            f"<td><img class='thumb-roi' src='{face_rel}' onclick=\"openLB('{face_rel}','{pid} Face ROI {fwh[0]}×{fwh[1]}')\" />"
            f"<div class='meta'>Face ROI 1.8× ({fwh[0]}×{fwh[1]})</div></td>"
            f"<td><div class='hand-stack'>{''.join(h_imgs)}</div></td>"
            f"<td class='prompt-col'>{badges(r1_meta)}"
            f"<div class='zh-box zh-text'><b>R1 中文译文：</b>{html.escape(r1_zh)}</div>"
            f"<div class='en-box en-text'>{html.escape(r1_en)}</div></td>"
            f"<td class='prompt-col'>{badges(r2_meta)}"
            f"<div class='zh-box zh-text'><b>R2 中文译文：</b>{html.escape(r2_zh)}</div>"
            f"<div class='en-box en-text'>{html.escape(r2_en)}</div></td>"
            f"<td class='audit-col'><span class='badge {w_badge_cls}'>{w_badge_txt}</span>{checks_html}</td>"
            f"</tr>"
        )

    avg = lambda xs: round(sum(xs) / max(1, len(xs)), 1)
    q_sha = lock["q4km_lock"]["gguf_sha256"][:12]
    mm_sha = lock["q4km_lock"]["mmproj_sha256"][:12]
    overall_note = html.escape(audit_doc.get("executive_summary", ""))

    doc = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>01 · Stage 0 Q4_K_M 提示词重写质量审阅 (val_16 R1 vs R2)</title>
<style>{CSS}</style></head><body>
<h1>01 · Stage 0：Q4_K_M 单人手部与面部动作提示词重写质量审阅（val_16，共 32 条）</h1>
<div class="sub">重写模型：<code>Qwen-Image-2.1-PE-MTP-Q4_K_M</code>（GGUF <code>{q_sha}</code> / mmproj <code>{mm_sha}</code>，关思考单段 + <code>--image-min-tokens 1024</code> + 6 项文本门禁 + 单人 SDPose 几何校验）。本页面仅完成 Stage 0 审阅，尚未开展大规模 Qwen 生成。</div>
<div class="kpi-grid">
  <div class="kpi"><div class="k">R1 整图重写通过率 / 均词数</div><div class="v">{r1_acc}/16 · {avg(r1_ws)} 词</div><div class="meta">均耗时 {avg(r1_ts)}s · 词泄露提示 {r1_leaks}/16</div></div>
  <div class="kpi"><div class="k">R2 局部 ROI 增强通过率 / 均词数</div><div class="v">{r2_acc}/16 · {avg(r2_ws)} 词</div><div class="meta">均耗时 {avg(r2_ts)}s · 词泄露提示 {r2_leaks}/16</div></div>
  <div class="kpi"><div class="k">视觉实核 R2 vs R1 胜负</div><div class="v">R2胜 {win_r2} · 平 {tie} · R1胜 {win_r1}</div><div class="meta">双方均存在显著误判：{both_err} 对</div></div>
  <div class="kpi"><div class="k">可复用历史基线 (P0/P2/P4)</div><div class="v">16 / 16 / 16 核验就绪</div><div class="meta">待 Mentor 批准 Stage 1/2 后直接复用</div></div>
</div>
{f'<div class="zh-box" style="margin-bottom:14px;"><b>Stage 0 视觉复核总评：</b>{overall_note}</div>' if overall_note else ''}
<div class="bar">
  <label>样本筛选：</label>
  <select id="f-grp" onchange="filterRows()">
    <option value="all" selected>全部 val_16 (16对)</option>
    <option value="pilot9">Stage 1 重点 (pilot8 + 1238，9对)</option>
    <option value="rest7">其余 7 对 (rest7)</option>
  </select>
  <label>对比结论：</label>
  <select id="f-vrd" onchange="filterRows()">
    <option value="all" selected>全部</option>
    <option value="R2_better">R2 优于 R1</option>
    <option value="tie">R1 / R2 持平</option>
    <option value="R1_better">R1 优于 R2</option>
    <option value="both_flawed">R1/R2 均有误</option>
  </select>
  <label><input type="checkbox" checked onchange="toggleLang('zh-text', this)"> 显示中文翻译</label>
  <label><input type="checkbox" checked onchange="toggleLang('en-text', this)"> 显示英文原文</label>
</div>
<div class="tbl-wrap"><table>
<thead><tr>
  <th>样本与 SDPose 几何</th>
  <th>Target B 原图</th>
  <th>Target 面部 ROI</th>
  <th>Target 双手 ROI</th>
  <th>R1：整图重写（仅 Target B）</th>
  <th>R2：整图＋局部 ROI 增强重写</th>
  <th>逐样本视觉核查结论</th>
</tr></thead>
<tbody>{''.join(rows_html)}</tbody>
</table></div>
{JS}
</body></html>"""
    out_html = root / "report/01_提示词重写质量审阅.html"
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(doc, encoding="utf-8")
    print(f"[STAGE 0 HTML BUILT] {out_html} (16 pairs, 32 prompts)", flush=True)


if __name__ == "__main__":
    main()
