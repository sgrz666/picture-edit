"""Aggregate native Qwen-Image-2.1 high-resolution results and build all 4 interactive HTML pages,
逐样本评分.csv, 盲评答案.csv, 视觉复核记录.csv (template + agent review hook), and summary.json.

Works seamlessly after Stage 2 (pilot 4 pairs) AND after Stage 3/4 (all 16 val_16 + 6 special pairs + seed43).
"""

import argparse
import csv
from html import escape
import json
from pathlib import Path
import random
from statistics import mean
from urllib.parse import quote

from hr_config import ARMS, ARM_BY_CODE, PILOT4_IDS

BASE_CSS = """
*{box-sizing:border-box}
body{margin:0;padding:18px 22px;background:#f4f3ef;color:#1b2623;font:14px/1.48 system-ui,"Microsoft YaHei",sans-serif}
h1{font-size:23px;margin:0 0 6px}
p.desc{color:#4b5652;margin:4px 0 12px;max-width:1200px}
.toolbar{position:sticky;top:0;z-index:20;background:#f4f3ef;padding:10px 0;border-bottom:1px solid #d1d6d0;
  display:flex;gap:10px;flex-wrap:wrap;align-items:center}
.toolbar label{font-size:13px;color:#33403c;display:inline-flex;align-items:center;gap:4px}
select,input[type=text],button{font:inherit;font-size:13px;padding:4px 8px;border:1px solid #bfc8c3;border-radius:4px;background:#fff;color:#1b2623}
button{cursor:pointer;background:#196553;color:#fff;border-color:#196553}
button.sec{background:#fff;color:#196553}
.card{background:#fff;border:1px solid #dbe0da;border-radius:8px;padding:12px;margin:14px 0}
.card-head{display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:10px;font-size:13px;color:#42504c}
.tags{display:inline-flex;gap:4px;flex-wrap:wrap}
.tag{background:#e7f1ee;color:#155848;padding:1px 7px;border-radius:10px;font-size:11.5px}
.tag.pilot{background:#fdebd0;color:#8e4b00;font-weight:600}
.tag.spec{background:#f5e1e4;color:#8c1f2e;font-weight:600}
.scroll-wrap{overflow-x:auto;padding-bottom:6px}
table.grid{border-collapse:separate;border-spacing:8px 0}
table.grid td{vertical-align:top;background:#fafaf8;border:1px solid #e6e9e4;border-radius:6px;padding:6px;text-align:center}
table.grid td.sticky0{position:sticky;left:0;z-index:5;background:#eef5f2;border-color:#b8d4ca}
table.grid td.sticky1{position:sticky;left:var(--sticky1-left,244px);z-index:5;background:#eef5f2;border-color:#b8d4ca}
.roi-img{width:var(--roi-size,224px);height:var(--roi-size,224px);object-fit:contain;display:block;margin:0 auto 5px;background:#111;border-radius:3px}
.full-img{height:340px;width:auto;max-width:270px;object-fit:contain;display:block;margin:0 auto 5px;background:#111;border-radius:3px}
.cap-title{font-weight:700;font-size:12.5px;color:#1d2825;margin-bottom:2px}
.meta{font-size:11.5px;color:#4f5c58;font-family:ui-monospace,Consolas,monospace;line-height:1.35}
.scores.hidden-scores{display:none}
.eq-badge{display:inline-block;background:#e4ecf7;color:#1f4b82;padding:0 5px;border-radius:4px;font-size:10.5px;margin-left:3px}
.miss{width:var(--roi-size,224px);height:var(--roi-size,224px);display:flex;align-items:center;justify-content:center;background:#eee;color:#933;font-size:13px;margin:0 auto 5px}
a{color:#156250;text-decoration:none}
a:hover{text-decoration:underline}
[hidden]{display:none !important}
"""


def fmt(v, nd=3):
    return "—" if v is None else f"{v:.{nd}f}"


def rel_url(exp_root: Path, report_dir: Path, abs_path_str: str | None) -> str | None:
    if not abs_path_str:
        return None
    p = Path(abs_path_str)
    # Handle server->local remapping cleanly: locate relative to exp_root or output/
    parts = p.parts
    for anchor in ("output", "data", "report"):
        if anchor in parts:
            idx = len(parts) - 1 - parts[::-1].index(anchor)
            rel = Path("..") / Path(*parts[idx:])
            return quote(rel.as_posix())
    try:
        rel = Path("..") / p.relative_to(exp_root)
        return quote(rel.as_posix())
    except Exception:
        return None


def avg_non_null(vals):
    xs = [x for x in vals if x is not None]
    return float(mean(xs)) if xs else None


def load_arm_records(exp_root: Path, arm_code: str, seed: int = 42) -> tuple[dict, dict]:
    arm = ARM_BY_CODE[arm_code]
    folder = arm.folder if seed == 42 else f"{arm.folder}_seed{seed}"
    arm_dir = exp_root / "output" / folder
    recs = {}
    if arm_dir.is_dir():
        for p in sorted(arm_dir.glob("*.json")):
            if p.name in ("pose.json", "metrics.json"):
                continue
            r = json.loads(p.read_text(encoding="utf8"))
            recs[r["pair_id"]] = r
    pose_p = arm_dir / "pose.json"
    pose_rows = json.loads(pose_p.read_text(encoding="utf8"))["rows"] if pose_p.is_file() else {}
    return recs, pose_rows


def collect_summary(exp_root: Path):
    samples_doc = json.loads((exp_root / "data/samples.json").read_text(encoding="utf8"))
    plan = json.loads((exp_root / "data/resolution_plan.json").read_text(encoding="utf8"))
    vae_p = exp_root / "output/metrics/vae_audit.json"
    vae_data = json.loads(vae_p.read_text(encoding="utf8")) if vae_p.is_file() else {}

    all_specs = samples_doc["val_16"] + samples_doc["special_test6"]
    arm_records = {}
    arm_poses = {}
    for arm in ARMS:
        recs, poses = load_arm_records(exp_root, arm.code, seed=42)
        arm_records[arm.code] = recs
        arm_poses[arm.code] = poses

    # Optional seed 43 arms
    seed43_records = {}
    seed43_poses = {}
    for code in ("A", "D"):
        recs, poses = load_arm_records(exp_root, code, seed=43)
        if recs:
            seed43_records[code] = recs
            seed43_poses[code] = poses

    # Aggregate metrics separately for pilot4, val_16, special_test6
    def summarize_group(specs_subset, recs_by_arm, poses_by_arm, deduplicate_f: bool = False):
        pids = [s["pair_id"] for s in specs_subset]
        out = {}
        for code, recs in recs_by_arm.items():
            rows = [recs[p] for p in pids if p in recs]
            if not rows:
                continue
            non_equiv_rows = [r for r in rows if r.get("equivalent_to") is None] if deduplicate_f else rows
            poses = [poses_by_arm.get(code, {}).get(r["pair_id"], {}) for r in rows]
            faces = [r["face"] for r in rows if r.get("face")]
            out[code] = {
                "count_total": len(rows),
                "count_unique_generated": len(non_equiv_rows),
                "count_equiv_to_D": sum(1 for r in rows if r.get("equivalent_to") == "D"),
                "oom_count": sum(1 for r in rows if r.get("oom")),
                "detected_rate": avg_non_null([1.0 if f["assigned"] else 0.0 for f in faces]),
                "glint": avg_non_null([f["glint"] for f in faces]),
                "w600k": avg_non_null([f["w600k"] for f in faces]),
                "nme": avg_non_null([f["nme"] for f in faces]),
                "center_err_norm": avg_non_null([f["center_err_norm"] for f in faces]),
                "face_w_px": avg_non_null([f["face_w_px"] for f in faces]),
                "face_area_px2": avg_non_null([f["face_area_px2"] for f in faces]),
                "target_face_tokens": avg_non_null([r["target_face_tokens"] for r in rows]),
                "lap_raw": avg_non_null([f["sharpness_raw_roi"]["laplacian_var"] for f in faces if f.get("sharpness_raw_roi")]),
                "lap_std256": avg_non_null([f["sharpness_std256"]["laplacian_var"] for f in faces if f.get("sharpness_std256")]),
                "ten_std256": avg_non_null([f["sharpness_std256"]["tenengrad"] for f in faces if f.get("sharpness_std256")]),
                "hf_std256": avg_non_null([f["sharpness_std256"]["hf_energy_ratio"] for f in faces if f.get("sharpness_std256")]),
                "contrast_std256": avg_non_null([f["sharpness_std256"]["local_contrast"] for f in faces if f.get("sharpness_std256")]),
                "lap_112": avg_non_null([f["sharpness_112"]["laplacian_var"] for f in faces if f.get("sharpness_112")]),
                "body17": avg_non_null([p.get("body17") for p in poses]),
                "hands42": avg_non_null([p.get("hands42") for p in poses]),
                "head5": avg_non_null([p.get("head5") for p in poses]),
                "exact_one_person_rate": avg_non_null([1.0 if p.get("exact_one_person") else 0.0 for p in poses if p.get("exact_one_person") is not None]),
                "peak_alloc_gib_mean": avg_non_null([r["resources"]["peak_allocated_gib"] for r in non_equiv_rows]),
                "peak_alloc_gib_max": max([r["resources"]["peak_allocated_gib"] for r in non_equiv_rows]) if non_equiv_rows else None,
                "peak_reserved_gib_max": max([r["resources"]["peak_reserved_gib"] for r in non_equiv_rows]) if non_equiv_rows else None,
                "denoise_sec_mean": avg_non_null([r["resources"]["transformer_denoise_sec"] for r in non_equiv_rows]),
                "total_sec_mean": avg_non_null([r["resources"]["total_sec"] for r in non_equiv_rows]),
                "vlm_sec_mean": avg_non_null([r["resources"]["vlm_encode_sec"] for r in non_equiv_rows]),
                "vae_enc_sec_mean": avg_non_null([r["resources"]["vae_encode_sec"] for r in non_equiv_rows]),
                "vae_dec_sec_mean": avg_non_null([r["resources"]["vae_decode_sec"] for r in non_equiv_rows]),
                "joint_seq_len_mean": avg_non_null([r["joint_transformer_seq_len"] for r in non_equiv_rows]),
                "target_tokens_mean": avg_non_null([r["target_tokens"] for r in non_equiv_rows]),
                "hist_512_exact_matches": sum(1 for r in rows if r.get("hist_512_padded_exact_match") is True),
            }
        return out

    # Summarize VAE study on val_16
    def summarize_vae(specs_subset):
        pids = [s["pair_id"] for s in specs_subset if s["pair_id"] in vae_data]
        res = {"count": len(pids), "source": {}, "target": {}}
        if not pids:
            return res
        cfg_names = list(vae_data[pids[0]]["source"].keys())
        for role in ("source", "target"):
            for cn in cfg_names:
                ents = [vae_data[p][role][cn] for p in pids if cn in vae_data[p][role]]
                res[role][cn] = {
                    "w600k": avg_non_null([e["face"]["w600k"] for e in ents]),
                    "glint": avg_non_null([e["face"]["glint"] for e in ents]),
                    "face_w_px": avg_non_null([e["face"]["face_w_px"] for e in ents]),
                    "lap_std256": avg_non_null([e["face"]["sharpness_std256"]["laplacian_var"] for e in ents if e["face"].get("sharpness_std256")]),
                    "ten_std256": avg_non_null([e["face"]["sharpness_std256"]["tenengrad"] for e in ents if e["face"].get("sharpness_std256")]),
                    "face256_psnr_vs_R0": avg_non_null([e["face256_psnr_vs_R0"] for e in ents]),
                    "face256_ssim_vs_R0": avg_non_null([e["face256_ssim_vs_R0"] for e in ents]),
                    "face256_lpips_vs_R0": avg_non_null([e["face256_lpips_vs_R0"] for e in ents]),
                    "full_psnr_vs_R0": avg_non_null([e["full_psnr_vs_R0"] for e in ents]),
                    "full_ssim_vs_R0": avg_non_null([e["full_ssim_vs_R0"] for e in ents]),
                }
        return res

    seed43_pair_details = {}
    for code in ("A", "D"):
        if code in seed43_records:
            seed43_pair_details[code] = {}
            for pid, r in seed43_records[code].items():
                f = r.get("face") or {}
                pr = seed43_poses.get(code, {}).get(pid, {})
                seed43_pair_details[code][pid] = {
                    "glint": f.get("glint"),
                    "w600k": f.get("w600k"),
                    "nme": f.get("nme"),
                    "face_w_px": f.get("face_w_px"),
                    "lap_std256": (f.get("sharpness_std256") or {}).get("laplacian_var"),
                    "body17": pr.get("body17"),
                    "hands42": pr.get("hands42"),
                }

    pilot4_specs = [s for s in samples_doc["val_16"] if s["pair_id"] in PILOT4_IDS]
    summary = {
        "pilot4_seed42": summarize_group(pilot4_specs, arm_records, arm_poses, deduplicate_f=True),
        "val16_seed42": summarize_group(samples_doc["val_16"], arm_records, arm_poses, deduplicate_f=True),
        "special_test6_seed42": summarize_group(samples_doc["special_test6"], arm_records, arm_poses, deduplicate_f=True),
        "seed43_stability_val16": summarize_group(samples_doc["val_16"], seed43_records, seed43_poses),
        "seed43_stability_pilot4": summarize_group(pilot4_specs, seed43_records, seed43_poses),
        "seed43_pair_details": seed43_pair_details,
        "vae_pilot4": summarize_vae(pilot4_specs),
        "vae_val16": summarize_vae(samples_doc["val_16"]),
        "vae_special_test6": summarize_vae(samples_doc["special_test6"]),
    }
    return samples_doc, plan, vae_data, arm_records, arm_poses, seed43_records, seed43_poses, summary


def build_html_01_face_roi(exp_root: Path, report_dir: Path, samples_doc, plan, vae_data, arm_records, arm_poses):
    """report/01_原生Qwen不同分辨率人脸对照.html"""
    all_specs = samples_doc["val_16"] + samples_doc["special_test6"]
    # Column order per Section 10.1: Source | GT | A(512) | B(HD->512) | C(512->HD) | E(1024) | F(1536) | D(Native)
    col_order = ["A", "B", "C", "E", "F", "D"]
    col_titles = {
        "A": "A · 512→512",
        "B": "B · 原图→512",
        "C": "C · 512→原图",
        "E": "E · 1024→1024",
        "F": "F · 1536→1536",
        "D": "D · 原图→原图",
    }

    cards = []
    for sp in all_specs:
        pid = sp["pair_id"]
        has_any = any(pid in arm_records[c] for c in col_order)
        if not has_any:
            continue
        grp = "pilot4" if sp["is_pilot4"] else sp["split_group"]
        tags_html = ""
        if sp["is_pilot4"]:
            tags_html += '<span class="tag pilot">先导4对</span>'
        if sp["split_group"] == "special_test6":
            tags_html += '<span class="tag spec">历史失败专项</span>'
        tags_html += "".join(f'<span class="tag">{escape(t)}</span>' for t in sp["tags"])

        # Reference Source & GT cells (from R0 VAE audit if present, else direct paths)
        v_pair = vae_data.get(pid, {})
        def ref_cell(role: str, title: str, sticky_cls: str, orig_info: dict):
            r0 = v_pair.get(role, {}).get("R0_原图RGB", {})
            rp = r0.get("face", {}).get("roi_paths", {})
            p256 = rel_url(exp_root, report_dir, rp.get("aligned256"))
            praw = rel_url(exp_root, report_dir, rp.get("raw"))
            pfix = rel_url(exp_root, report_dir, rp.get("fixedbox"))
            p112 = rel_url(exp_root, report_dir, rp.get("aligned112"))
            pfull = rel_url(exp_root, report_dir, r0.get("image_path"))
            fw = r0.get("face", {}).get("face_w_px")
            oh, ow = orig_info["hw"]
            if p256 or praw:
                src0 = p256 or praw
                img_el = (
                    f'<a href="{pfull or src0}" target="_blank">'
                    f'<img class="roi-img switchable" loading="lazy" src="{src0}" '
                    f'data-aligned256="{p256 or ""}" data-raw="{praw or ""}" '
                    f'data-fixedbox="{pfix or ""}" data-aligned112="{p112 or ""}" alt="{escape(title)}"></a>'
                )
            else:
                img_el = '<div class="miss">待生成R0</div>'
            return (
                f'<td class="{sticky_cls}">{img_el}'
                f'<div class="cap-title">{escape(title)}</div>'
                f'<div class="meta">{ow}×{oh} · faceW={fmt(fw, 1)}px</div></td>'
            )

        tds = [
            ref_cell("source", "高清 Source", "sticky0", sp["source_rgb"]),
            ref_cell("target", "高清 Target GT", "sticky1", sp["target_rgb"]),
        ]

        for code in col_order:
            rec = arm_records[code].get(pid)
            if rec is None:
                tds.append(f'<td data-arm="{code}"><div class="miss">未运行</div><div class="cap-title">{col_titles[code]}</div></td>')
                continue
            eq_tag = f'<span class="eq-badge">={rec["equivalent_to"]}</span>' if rec.get("equivalent_to") else ""
            if rec.get("oom"):
                tds.append(f'<td data-arm="{code}"><div class="miss">OOM</div><div class="cap-title">{col_titles[code]}</div></td>')
                continue
            f = rec["face"]
            rp = f.get("roi_paths", {}) if f else {}
            p256 = rel_url(exp_root, report_dir, rp.get("aligned256"))
            praw = rel_url(exp_root, report_dir, rp.get("raw"))
            pfix = rel_url(exp_root, report_dir, rp.get("fixedbox"))
            p112 = rel_url(exp_root, report_dir, rp.get("aligned112"))
            pfull = rel_url(exp_root, report_dir, rec.get("final_image_path"))
            src0 = p256 or pfix or praw
            if src0:
                img_el = (
                    f'<a href="{pfull or src0}" target="_blank">'
                    f'<img class="roi-img switchable" loading="lazy" src="{src0}" '
                    f'data-aligned256="{p256 or pfix or ""}" data-raw="{praw or pfix or ""}" '
                    f'data-fixedbox="{pfix or ""}" data-aligned112="{p112 or pfix or ""}" alt="{code}"></a>'
                )
            else:
                img_el = '<div class="miss">未检出脸</div>'
            oh, ow = rec["final_unpadded_hw"]
            pose_r = arm_poses[code].get(pid, {})
            lap256 = f["sharpness_std256"]["laplacian_var"] if (f and f.get("sharpness_std256")) else None
            tds.append(
                f'<td data-arm="{code}">{img_el}'
                f'<div class="cap-title">{col_titles[code]}{eq_tag}</div>'
                f'<div class="meta">{ow}×{oh} · faceW={fmt(f["face_w_px"] if f else None, 1)}px · tok={rec["target_face_tokens"]}</div>'
                f'<div class="meta scores">w600k={fmt(f["w600k"] if f else None)} · glint={fmt(f["glint"] if f else None)}<br>'
                f'NME={fmt(f["nme"] if f else None, 4)} · Lap256={fmt(lap256, 0)} · B17={fmt(pose_r.get("body17"), 3)}</div></td>'
            )

        cards.append(
            f'<div class="card" data-case="{escape(pid)}" data-split="{escape(sp["split_group"])}" '
            f'data-pilot="{1 if sp["is_pilot4"] else 0}" data-tags="{escape(" ".join(sp["tags"]))}">'
            f'<div class="card-head"><div><b>{escape(pid)}</b> · note={escape(sp["note_id"])} '
            f'<span class="tags">{tags_html}</span></div></div>'
            f'<div class="scroll-wrap"><table class="grid"><tr>{"".join(tds)}</tr></table></div></div>'
        )

    arm_checks = "".join(
        f'<label><input type="checkbox" class="arm-cb" value="{c}" checked> {c}</label>' for c in col_order
    )
    html = f"""<!doctype html><html lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>01 · 原生 Qwen-Image-2.1 不同分辨率人脸 ROI 对照</title><style>{BASE_CSS}</style></head><body>
<h1>01 · 原生 Qwen-Image-2.1 不同分辨率人脸 ROI 对照（零 Adapter）</h1>
<p class="desc">固定原生 Qwen-Image-2.1、40 步 ODE、seed=42、零超分/零锐化。左侧固定高清 Source 与高清 Target GT 参考列；支持切换 4 种裁剪方式（高清 256 直接对齐、原始像素零插值、固定目标框、统一 112 识别输入）与 112/224/336/448 显示尺寸。点击任意人脸打开完整原图。</p>
<div class="toolbar">
  <label>样本集：<select id="subset">
    <option value="pilot4" selected>先导 4 对（默认）</option>
    <option value="val_16">正式验证集 val_16（16 对）</option>
    <option value="special_test6">历史失败专项（6 对）</option>
    <option value="all">全部样本</option>
  </select></label>
  <label>裁剪模式：<select id="cropmode">
    <option value="aligned256" selected>C. 高清对齐 256×256（原图直裁）</option>
    <option value="raw">A. 原始像素 ROI（零缩放/零对齐）</option>
    <option value="fixedbox">固定目标框 ROI（查定位误差）</option>
    <option value="aligned112">B. 统一 112×112（识别器输入）</option>
  </select></label>
  <label>显示尺寸：<select id="roisize">
    <option value="112">112px</option>
    <option value="224" selected>224px</option>
    <option value="336">336px</option>
    <option value="448">448px</option>
  </select></label>
  <label><input type="checkbox" id="hidescore"> 隐藏自动评分</label>
  <span>显示组：{arm_checks}</span>
  <input type="text" id="q" placeholder="搜索样本号/标签" size="18">
  <output id="cnt"></output>
</div>
<main>{"".join(cards)}</main>
<script>
function updateAll(){{
  const sub=document.getElementById('subset').value;
  const q=document.getElementById('q').value.trim().toLowerCase();
  const cm=document.getElementById('cropmode').value;
  const sz=parseInt(document.getElementById('roisize').value,10);
  const hide=document.getElementById('hidescore').checked;
  document.documentElement.style.setProperty('--roi-size', sz+'px');
  document.documentElement.style.setProperty('--sticky1-left', (sz+20)+'px');
  for(const img of document.querySelectorAll('img.switchable')){{
    const next=img.dataset[cm];
    if(next && img.getAttribute('src')!==next) img.setAttribute('src', next);
  }}
  for(const sc of document.querySelectorAll('.scores')) sc.classList.toggle('hidden-scores', hide);
  const visArms=new Set([...document.querySelectorAll('.arm-cb:checked')].map(c=>c.value));
  for(const td of document.querySelectorAll('td[data-arm]')) td.hidden=!visArms.has(td.dataset.arm);
  let n=0;
  for(const c of document.querySelectorAll('.card')){{
    let ok=true;
    if(sub==='pilot4') ok=(c.dataset.pilot==='1');
    else if(sub!=='all') ok=(c.dataset.split===sub);
    if(ok && q) ok=(c.dataset.case+' '+c.dataset.tags).toLowerCase().includes(q);
    c.hidden=!ok;
    if(ok) n++;
  }}
  document.getElementById('cnt').textContent='显示 '+n+' 对';
}}
document.addEventListener('change',updateAll);
document.addEventListener('input',updateAll);
updateAll();
</script></body></html>"""
    (report_dir / "01_原生Qwen不同分辨率人脸对照.html").write_text(html, encoding="utf8")


def build_html_02_vae(exp_root: Path, report_dir: Path, samples_doc, vae_data):
    """report/02_原图缩放与VAE重建人脸对照.html"""
    all_specs = samples_doc["val_16"] + samples_doc["special_test6"]
    cols = [
        ("R0_原图RGB", "R0 原图"),
        ("R1_缩放512", "R1 512缩放"),
        ("V1_VAE512", "V1 512 VAE"),
        ("R2_缩放1024", "R2 1024缩放"),
        ("V2_VAE1024", "V2 1024 VAE"),
        ("R3_缩放1536", "R3 1536缩放"),
        ("V3_VAE1536", "V3 1536 VAE"),
        ("R4_原图Padding", "R4 原图Pad"),
        ("V4_VAE原图", "V4 原图VAE"),
    ]
    cards = []
    for sp in all_specs:
        pid = sp["pair_id"]
        if pid not in vae_data:
            continue
        for role, role_zh in [("source", "Source 源图"), ("target", "Target GT 目标图")]:
            rmap = vae_data[pid][role]
            tds = []
            for idx, (ckey, clbl) in enumerate(cols):
                ent = rmap.get(ckey)
                if not ent:
                    continue
                f = ent["face"]
                rp = f.get("roi_paths", {})
                p256 = rel_url(exp_root, report_dir, rp.get("aligned256"))
                praw = rel_url(exp_root, report_dir, rp.get("raw"))
                p112 = rel_url(exp_root, report_dir, rp.get("aligned112"))
                pfull = rel_url(exp_root, report_dir, ent.get("image_path")) if ckey == "R0_原图RGB" else praw
                src0 = p256 or praw
                cls = "sticky0" if idx == 0 else ""
                img_el = (
                    f'<a href="{pfull or src0}" target="_blank">'
                    f'<img class="roi-img switchable" loading="lazy" src="{src0}" '
                    f'data-aligned256="{p256 or ""}" data-raw="{praw or ""}" data-aligned112="{p112 or ""}"></a>'
                    if src0 else '<div class="miss">未检出</div>'
                )
                uh, uw = ent["unpadded_hw"]
                lap256 = f["sharpness_std256"]["laplacian_var"] if f.get("sharpness_std256") else None
                tds.append(
                    f'<td class="{cls}">{img_el}<div class="cap-title">{clbl}</div>'
                    f'<div class="meta">{uw}×{uh} · faceW={fmt(f["face_w_px"], 1)}px</div>'
                    f'<div class="meta scores">w600k={fmt(f["w600k"])} · Lap256={fmt(lap256, 0)}<br>'
                    f'PSNR={fmt(ent["face256_psnr_vs_R0"], 2)} · SSIM={fmt(ent["face256_ssim_vs_R0"], 3)}</div></td>'
                )
            cards.append(
                f'<div class="card" data-case="{escape(pid)}" data-role="{role}" data-pilot="{1 if sp["is_pilot4"] else 0}" data-split="{escape(sp["split_group"])}">'
                f'<div class="card-head"><b>{escape(pid)} · {role_zh}</b></div>'
                f'<div class="scroll-wrap"><table class="grid"><tr>{"".join(tds)}</tr></table></div></div>'
            )

    html = f"""<!doctype html><html lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>02 · 原图缩放与 Qwen VAE 重建人脸对照</title><style>{BASE_CSS}</style></head><body>
<h1>02 · 原图缩放与 Qwen-Image-2.1 原生 VAE 重建人脸对照</h1>
<p class="desc">将「输入缩放损失 (R0→R1/R2/R3/R4)」与「原生 VAE 编解码损失 (R→V)」彻底拆解（不经过 Transformer 去噪）。Source 与 Target GT 分行展示。</p>
<div class="toolbar">
  <label>样本集：<select id="subset"><option value="pilot4" selected>先导 4 对</option><option value="val_16">val_16</option><option value="special_test6">专项 6 对</option><option value="all">全部</option></select></label>
  <label>角色：<select id="role"><option value="all">Source + GT</option><option value="source">仅 Source</option><option value="target">仅 Target GT</option></select></label>
  <label>裁剪：<select id="cropmode"><option value="aligned256" selected>高清对齐 256</option><option value="raw">原始像素 ROI</option><option value="aligned112">统一 112</option></select></label>
  <label>尺寸：<select id="roisize"><option value="112">112px</option><option value="224" selected>224px</option><option value="336">336px</option><option value="448">448px</option></select></label>
  <output id="cnt"></output>
</div>
<main>{"".join(cards)}</main>
<script>
function upd(){{
  const sub=document.getElementById('subset').value;
  const role=document.getElementById('role').value;
  const cm=document.getElementById('cropmode').value;
  const sz=parseInt(document.getElementById('roisize').value,10);
  document.documentElement.style.setProperty('--roi-size', sz+'px');
  for(const img of document.querySelectorAll('img.switchable')){{ if(img.dataset[cm]) img.src=img.dataset[cm]; }}
  let n=0;
  for(const c of document.querySelectorAll('.card')){{
    let ok=(role==='all'||c.dataset.role===role);
    if(ok){{ if(sub==='pilot4') ok=(c.dataset.pilot==='1'); else if(sub!=='all') ok=(c.dataset.split===sub); }}
    c.hidden=!ok; if(ok) n++;
  }}
  document.getElementById('cnt').textContent='显示 '+n+' 行';
}}
document.addEventListener('change',upd); upd();
</script></body></html>"""
    (report_dir / "02_原图缩放与VAE重建人脸对照.html").write_text(html, encoding="utf8")


def build_html_03_full(exp_root: Path, report_dir: Path, samples_doc, vae_data, arm_records, arm_poses):
    """report/03_不同分辨率完整图片对照.html"""
    all_specs = samples_doc["val_16"] + samples_doc["special_test6"]
    col_order = ["A", "B", "C", "D", "E", "F"]
    cards = []
    for sp in all_specs:
        pid = sp["pair_id"]
        if not any(pid in arm_records[c] for c in col_order):
            continue
        v_pair = vae_data.get(pid, {})
        src_u = rel_url(exp_root, report_dir, v_pair.get("source", {}).get("R0_原图RGB", {}).get("image_path"))
        gt_u = rel_url(exp_root, report_dir, v_pair.get("target", {}).get("R0_原图RGB", {}).get("image_path"))
        pose_u = rel_url(exp_root, report_dir, str(exp_root / "output/参考图与重建" / pid / "target_pose_raw.png"))

        def fcell(title, u, meta=""):
            el = f'<a href="{u}" target="_blank"><img class="full-img" loading="lazy" src="{u}"></a>' if u else '<div class="miss">无图</div>'
            return f'<td>{el}<div class="cap-title">{escape(title)}</div><div class="meta">{escape(meta)}</div></td>'

        tds = [
            fcell("Source 原图", src_u, f"{sp['source_rgb']['hw'][1]}×{sp['source_rgb']['hw'][0]}"),
            fcell("Target 骨架", pose_u, f"{sp['raw_skeleton']['hw'][1]}×{sp['raw_skeleton']['hw'][0]}"),
            fcell("Target GT", gt_u, f"{sp['target_rgb']['hw'][1]}×{sp['target_rgb']['hw'][0]}"),
        ]
        for code in col_order:
            rec = arm_records[code].get(pid)
            if not rec or rec.get("oom"):
                tds.append(f'<td><div class="miss">{"OOM" if rec else "未跑"}</div><div class="cap-title">{code}</div></td>')
                continue
            u = rel_url(exp_root, report_dir, rec.get("final_image_path"))
            pr = arm_poses[code].get(pid, {})
            oh, ow = rec["final_unpadded_hw"]
            eq = f" (={rec['equivalent_to']})" if rec.get("equivalent_to") else ""
            tds.append(
                fcell(
                    f"{code}{eq}",
                    u,
                    f"{ow}×{oh} | B17={fmt(pr.get('body17'), 3)} H42={fmt(pr.get('hands42'), 3)} 人={pr.get('people', '—')}",
                )
            )
        cards.append(
            f'<div class="card" data-case="{escape(pid)}" data-pilot="{1 if sp["is_pilot4"] else 0}" data-split="{escape(sp["split_group"])}">'
            f'<div class="card-head"><b>{escape(pid)}</b> · {" ".join(sp["tags"])}</div>'
            f'<div class="scroll-wrap"><table class="grid"><tr>{"".join(tds)}</tr></table></div></div>'
        )

    html = f"""<!doctype html><html lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>03 · 不同分辨率完整图片对照</title><style>{BASE_CSS}</style></head><body>
<h1>03 · 原生 Qwen-Image-2.1 不同分辨率完整图片对照</h1>
<p class="desc">检查高清生成下的姿态跟随、原姿态残留、多余手脚、身体结构、背景漂移、服饰变化与人数一致性。点击任意图片查看原始像素。</p>
<div class="toolbar">
  <label>样本集：<select id="subset"><option value="pilot4" selected>先导 4 对</option><option value="val_16">val_16</option><option value="special_test6">专项 6 对</option><option value="all">全部</option></select></label>
  <output id="cnt"></output>
</div>
<main>{"".join(cards)}</main>
<script>
function upd(){{
  const sub=document.getElementById('subset').value; let n=0;
  for(const c of document.querySelectorAll('.card')){{
    let ok=(sub==='all')||(sub==='pilot4'?c.dataset.pilot==='1':c.dataset.split===sub);
    c.hidden=!ok; if(ok) n++;
  }}
  document.getElementById('cnt').textContent='显示 '+n+' 对';
}}
document.addEventListener('change',upd); upd();
</script></body></html>"""
    (report_dir / "03_不同分辨率完整图片对照.html").write_text(html, encoding="utf8")


def build_html_04_blind(exp_root: Path, report_dir: Path, samples_doc, vae_data, arm_records):
    """report/04_随机人脸ROI盲评.html + 盲评答案.csv + 视觉复核记录.csv"""
    all_specs = samples_doc["val_16"] + samples_doc["special_test6"]
    rng = random.Random(20261221)
    cards = []
    ans_rows = []
    rev_rows = []

    for sp in all_specs:
        pid = sp["pair_id"]
        # Collect unique (non-duplicate-equivalent) completed arms for this pair
        avail = [c for c in ["A", "B", "C", "D", "E", "F"] if pid in arm_records[c] and not arm_records[c][pid].get("oom") and arm_records[c][pid].get("equivalent_to") is None]
        if len(avail) < 2:
            continue
        rng.shuffle(avail)
        v_pair = vae_data.get(pid, {})
        src256 = rel_url(exp_root, report_dir, v_pair.get("source", {}).get("R0_原图RGB", {}).get("face", {}).get("roi_paths", {}).get("aligned256"))
        gt256 = rel_url(exp_root, report_dir, v_pair.get("target", {}).get("R0_原图RGB", {}).get("face", {}).get("roi_paths", {}).get("aligned256"))
        tds = [
            f'<td class="sticky0"><img class="roi-img" loading="lazy" src="{src256 or ""}"><div class="cap-title">高清 Source</div></td>',
            f'<td class="sticky1"><img class="roi-img" loading="lazy" src="{gt256 or ""}"><div class="cap-title">高清 Target GT</div></td>',
        ]
        for idx, code in enumerate(avail):
            lbl = chr(65 + idx)
            rec = arm_records[code][pid]
            rp = rec["face"]["roi_paths"] if rec.get("face") else {}
            u256 = rel_url(exp_root, report_dir, rp.get("aligned256") or rp.get("fixedbox"))
            uraw = rel_url(exp_root, report_dir, rp.get("raw") or rp.get("fixedbox"))
            tds.append(
                f'<td><img class="roi-img switchable" loading="lazy" src="{u256 or ""}" '
                f'data-aligned256="{u256 or ""}" data-raw="{uraw or ""}">'
                f'<div class="cap-title">候选 {lbl}</div></td>'
            )
            ans_rows.append([pid, sp["split_group"], lbl, code, ARM_BY_CODE[code].label, f"{rec['final_unpadded_hw'][1]}x{rec['final_unpadded_hw'][0]}"])
            rev_rows.append([pid, sp["split_group"], lbl, "", "", "", "", "", "", "", "待人工独立盲评"])
        cards.append(
            f'<div class="card" data-case="{escape(pid)}" data-pilot="{1 if sp["is_pilot4"] else 0}" data-split="{escape(sp["split_group"])}">'
            f'<div class="card-head"><b>{escape(pid)}</b>（盲测候选 {len(avail)} 组，隐藏分辨率与自动指标）</div>'
            f'<div class="scroll-wrap"><table class="grid"><tr>{"".join(tds)}</tr></table></div></div>'
        )

    with (report_dir / "盲评答案.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["样本", "分组", "盲测列", "组别代码", "配置说明", "实际输出尺寸"])
        w.writerows(ans_rows)

    rev_p = report_dir / "视觉复核记录.csv"
    with rev_p.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["样本", "分组", "盲测列", "身份相似度", "五官还原", "细节保真", "自然程度", "表情", "头部方向", "综合偏好", "复核人标注"])
        w.writerows(rev_rows)

    html = f"""<!doctype html><html lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>04 · 随机人脸 ROI 视觉盲评</title><style>{BASE_CSS}</style></head><body>
<h1>04 · 原生 Qwen 不同分辨率随机人脸 ROI 盲评</h1>
<p class="desc">每行候选顺序已随机打乱，隐藏分辨率、组别代码与全部自动指标（等价去重，避免重复展示相同配置）。请对照左侧高清 Source 与 GT 独立判断身份相似度、五官还原、细节保真、自然度、表情与头部朝向；答案见同目录 <code>盲评答案.csv</code>。</p>
<div class="toolbar">
  <label>样本集：<select id="subset"><option value="pilot4" selected>先导 4 对</option><option value="val_16">val_16</option><option value="special_test6">专项 6 对</option><option value="all">全部</option></select></label>
  <label>裁剪：<select id="cropmode"><option value="aligned256" selected>高清对齐 256</option><option value="raw">原始像素 ROI</option></select></label>
  <label>尺寸：<select id="roisize"><option value="112">112px</option><option value="224" selected>224px</option><option value="336">336px</option><option value="448">448px</option></select></label>
  <output id="cnt"></output>
</div>
<main>{"".join(cards)}</main>
<script>
function upd(){{
  const sub=document.getElementById('subset').value;
  const cm=document.getElementById('cropmode').value;
  const sz=parseInt(document.getElementById('roisize').value,10);
  document.documentElement.style.setProperty('--roi-size', sz+'px');
  document.documentElement.style.setProperty('--sticky1-left', (sz+20)+'px');
  for(const img of document.querySelectorAll('img.switchable')){{ if(img.dataset[cm]) img.src=img.dataset[cm]; }}
  let n=0;
  for(const c of document.querySelectorAll('.card')){{
    let ok=(sub==='all')||(sub==='pilot4'?c.dataset.pilot==='1':c.dataset.split===sub);
    c.hidden=!ok; if(ok) n++;
  }}
  document.getElementById('cnt').textContent='显示 '+n+' 对';
}}
document.addEventListener('change',upd); upd();
</script></body></html>"""
    (report_dir / "04_随机人脸ROI盲评.html").write_text(html, encoding="utf8")


def write_per_sample_csv(report_dir: Path, samples_doc, arm_records, arm_poses):
    all_specs = samples_doc["val_16"] + samples_doc["special_test6"]
    rows_out = []
    for sp in all_specs:
        pid = sp["pair_id"]
        for arm in ARMS:
            rec = arm_records[arm.code].get(pid)
            if not rec:
                continue
            f = rec.get("face") or {}
            pr = arm_poses[arm.code].get(pid, {})
            res = rec.get("resources") or {}
            oh, ow = rec["final_unpadded_hw"] if rec.get("final_unpadded_hw") else (None, None)
            rows_out.append([
                pid, sp["note_id"], sp["split_group"], int(sp["is_pilot4"]),
                arm.code, arm.label, rec.get("equivalent_to") or "",
                f"{ow}x{oh}" if ow else "", rec.get("target_tokens"), rec.get("target_face_tokens"),
                rec.get("joint_transformer_seq_len"),
                f.get("assigned"), f.get("face_w_px"), f.get("face_h_px"),
                f.get("glint"), f.get("w600k"), f.get("nme"), f.get("center_err_norm"),
                (f.get("sharpness_raw_roi") or {}).get("laplacian_var"),
                (f.get("sharpness_std256") or {}).get("laplacian_var"),
                (f.get("sharpness_std256") or {}).get("tenengrad"),
                (f.get("sharpness_std256") or {}).get("hf_energy_ratio"),
                (f.get("sharpness_std256") or {}).get("local_contrast"),
                pr.get("body17"), pr.get("hands42"), pr.get("head5"), pr.get("people"),
                res.get("peak_allocated_gib"), res.get("peak_reserved_gib"),
                res.get("vlm_encode_sec"), res.get("vae_encode_sec"),
                res.get("transformer_denoise_sec"), res.get("vae_decode_sec"), res.get("total_sec"),
                rec.get("hist_512_padded_exact_match"), rec.get("oom"),
            ])
    with (report_dir / "逐样本评分.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "pair_id", "note_id", "split_group", "is_pilot4",
            "arm", "arm_label", "equivalent_to",
            "output_wh", "target_tokens", "target_face_tokens", "joint_seq_len",
            "face_assigned", "face_w_px", "face_h_px",
            "glint", "w600k", "nme", "center_err_norm",
            "lap_raw", "lap_std256", "ten_std256", "hf_std256", "contrast_std256",
            "body17", "hands42", "head5", "people",
            "peak_alloc_gib", "peak_reserved_gib",
            "vlm_sec", "vae_enc_sec", "denoise_sec", "vae_dec_sec", "total_sec",
            "hist_512_exact_match", "oom",
        ])
        w.writerows(rows_out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("exp_root", type=Path)
    args = parser.parse_args()
    exp_root = args.exp_root
    report_dir = exp_root / "report"
    report_dir.mkdir(parents=True, exist_ok=True)

    # Also copy raw target skeleton PNGs into output/参考图与重建/<pid>/target_pose_raw.png for HTML 03 offline viewing
    samples_doc, plan, vae_data, arm_records, arm_poses, s43_recs, s43_poses, summary = collect_summary(exp_root)
    for sp in (samples_doc["val_16"] + samples_doc["special_test6"]):
        pid = sp["pair_id"]
        src_sk = Path(sp["raw_skeleton"]["path"])
        dst_sk = exp_root / "output/参考图与重建" / pid / "target_pose_raw.png"
        if src_sk.is_file() and not dst_sk.is_file():
            dst_sk.parent.mkdir(parents=True, exist_ok=True)
            dst_sk.write_bytes(src_sk.read_bytes())

    (report_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    write_per_sample_csv(report_dir, samples_doc, arm_records, arm_poses)
    build_html_01_face_roi(exp_root, report_dir, samples_doc, plan, vae_data, arm_records, arm_poses)
    build_html_02_vae(exp_root, report_dir, samples_doc, vae_data)
    build_html_03_full(exp_root, report_dir, samples_doc, vae_data, arm_records, arm_poses)
    build_html_04_blind(exp_root, report_dir, samples_doc, vae_data, arm_records)
    print(f"Built all 4 HTMLs, CSVs, and summary.json in {report_dir}", flush=True)


if __name__ == "__main__":
    main()
