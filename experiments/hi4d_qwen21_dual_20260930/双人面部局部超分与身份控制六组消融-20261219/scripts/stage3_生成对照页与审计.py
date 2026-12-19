"""Stage 3 (local): Verify 12 renders, export CSV/JSON summary, build visual audit sheets and interactive Chinese HTML board."""
from __future__ import annotations

import csv
import hashlib
import json
import statistics
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ARM_ORDER = [
    "1_基线_纯Qwen无超分",
    "2_基线加AB面部超分给Qwen",
    "3_基线加双面部LoRA",
    "4_基线加原生FaceID_无超分",
    "5_基线加原生FaceID_AB超分给Qwen与Adapter",
    "6_基线加原生FaceID_AB超分仅给Adapter",
]
ARM_SHORT = {
    "1_基线_纯Qwen无超分": "1 · 纯Qwen无超分",
    "2_基线加AB面部超分给Qwen": "2 · +AB超分给Qwen",
    "3_基线加双面部LoRA": "3 · +双面部LoRA",
    "4_基线加原生FaceID_无超分": "4 · +原生FaceID(无SR)",
    "5_基线加原生FaceID_AB超分给Qwen与Adapter": "5 · +FaceID(SR全给)",
    "6_基线加原生FaceID_AB超分仅给Adapter": "6 · +FaceID(SR仅Adapter)",
}

PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>双人面部局部超分与身份控制六组消融 · 纯 Qwen2.1 基座</title>
<style>
:root{--bg:#f6f5f0;--card:#fff;--ink:#1f3331;--muted:#596864;--line:#ced6cf;--accent:#1b4d46;--good:#0f6b4b;--bad:#a83232}
*{box-sizing:border-box}
body{max-width:1400px;background:var(--bg);color:var(--ink);margin:20px auto;padding:0 18px 48px;font:14px/1.6 system-ui,-apple-system,sans-serif}
a{color:#0c665c;text-decoration:none}a:hover{text-decoration:underline}
h1{font-size:25px;margin:4px 0 8px}h2{font-size:18px;margin:26px 0 10px;border-bottom:1px solid var(--line);padding-bottom:4px}h3{font-size:15px;margin:12px 0 6px}
header,nav,.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap}header{justify-content:space-between}
button,select{font:inherit;padding:6px 11px;border-radius:4px;border:1px solid #aeb8af;color:inherit;background:#fff;cursor:pointer}
button[aria-pressed=true]{color:#fff;background:var(--accent);border-color:var(--accent)}
#top{position:sticky;top:0;z-index:20;background:#f6f5f0f5;padding:10px 0;border-block:1px solid var(--line);justify-content:space-between}
.refs{display:grid;grid-template-columns:repeat(5,minmax(0,210px));gap:10px;margin:12px 0}
.full-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin:12px 0}
.face-grid{display:grid;grid-template-columns:repeat(9,minmax(0,1fr));gap:8px;margin:8px 0 14px}
figure{margin:0;background:var(--card);border:1px solid var(--line);border-radius:6px;padding:8px;min-width:0}
figure.hl{border:2px solid var(--accent);box-shadow:0 2px 8px rgba(27,77,70,.12)}
figure img{display:block;width:100%;border-radius:3px;background:#ecebe6}
figcaption{font-weight:600;font-size:13px;margin:0 0 5px;display:flex;justify-content:space-between;align-items:center;gap:4px}
.meta{font-size:12px;color:var(--muted);font-variant-numeric:tabular-nums;margin-top:5px;line-height:1.45}
.up{color:var(--good);font-weight:600}.dn{color:var(--bad);font-weight:600}
.badge{display:inline-block;padding:1px 6px;border-radius:3px;font-size:11px;font-weight:600}
.badge.err{background:#f8e2e2;color:var(--bad)}.badge.ok{background:#e1f2eb;color:var(--good)}
.duo{display:grid;grid-template-columns:1fr 1fr;gap:14px;max-width:1060px;margin:10px 0}
.duo select{width:100%;margin-bottom:8px}.duo-faces{display:grid;grid-template-columns:1fr 1fr;gap:8px}
table{border-collapse:collapse;width:100%;background:var(--card);border:1px solid var(--line);font-size:13px;font-variant-numeric:tabular-nums;white-space:nowrap}
th,td{padding:6px 8px;border-bottom:1px solid #e0e6e0;text-align:right}
th:first-child,td:first-child{text-align:left}thead th{background:#edf2ee;font-weight:600}
tr.hl td{background:#e7f1ec}.note{font-size:13px;color:var(--muted);margin:6px 0}
@media(max-width:960px){.full-grid{grid-template-columns:repeat(2,minmax(0,1fr))}.face-grid{grid-template-columns:repeat(3,minmax(0,1fr))}.duo{grid-template-columns:1fr}}
</style>
<header>
  <small>纯 Qwen-Image-2.1 基座（关闭 Body/PoseLink/Interaction/Hand） / 40 步 ODE / seed 42 / 576×768 / Kandinsky-ImageSR-2.0 x2_c0</small>
  <nav><a href="people.csv">逐人 CSV</a><a href="images.csv">逐图 CSV</a><a href="summary.json">汇总 JSON</a></nav>
</header>
<h1>双人面部局部超分与身份控制六组消融</h1>
<p class="note">所有实验均关闭 Body / PoseLink / Interaction / Hand 分支；无 AB 超分给 Qwen 的组别（1/3/4/6）采用 2-Ref（源图 + 合并骨架），给 Qwen 输入 AB 面部超分的组别（2/5）采用 4-Ref（源图 + 合并骨架 + A超分256 + B超分256）。人脸裁剪按目标图锁定 SCRFD 框同尺度放大，无任何锐化/增强。</p>
<nav id="top">
  <div class="row" id="sceneBtns"></div>
  <label><input type="checkbox" id="showTgt"> 显示离线目标原图（不入生成）</label>
</nav>
<p id="sceneInfo" class="note"></p>
<div class="refs" id="refStrip"></div>

<h2>1. 六组整图对比</h2>
<div class="full-grid" id="fullGrid"></div>

<h2>2. 同尺度逐人脸部裁剪（增量相对 1 · 纯Qwen无超分）</h2>
<h3>人物 1（源图左侧 A）</h3><div class="face-grid" id="faceRow0"></div>
<h3>人物 2（源图右侧 B）</h3><div class="face-grid" id="faceRow1"></div>

<h2>3. 自由双图对比</h2>
<div class="row" id="presetBtns"></div>
<div class="row" id="duoModeBtns" style="margin-top:8px"></div>
<div class="duo">
  <div><select id="selL" aria-label="左组"></select><div id="paneL"></div></div>
  <div><select id="selR" aria-label="右组"></select><div id="paneR"></div></div>
</div>

<h2>4. 当前场景逐组明细</h2>
<div style="overflow:auto"><table>
<thead><tr><th>实验组</th><th>P1 Glint</th><th>P2 Glint</th><th>P1 w600k</th><th>P2 w600k</th><th>P1 NME ↓</th><th>P2 NME ↓</th><th>Pose ↑</th><th>Hands ↑</th><th>2人检出</th><th>BG L1 ↓</th></tr></thead>
<tbody id="sceneTable"></tbody>
</table></div>

<h2>5. 两场景均值总表（图级指标按图去重，4 脸位 / 2 图）</h2>
<div style="overflow:auto"><table>
<thead><tr><th>实验组</th><th>Glint 均值 (n)</th><th>w600k 均值 (n)</th><th>w600k 跨人</th><th>五点 NME ↓</th><th>Sharp</th><th>Pose ↑</th><th>Hands ↑</th><th>局部手势 ↑</th><th>双人检出</th><th>Source A BG L1 ↓</th></tr></thead>
<tbody id="globalTable"></tbody>
</table></div>

<script>
const DB = DATA_HERE;
const ARMS = DB.arm_order;
const el = id => document.getElementById(id);
const fmt = (x,d=3) => x==null ? '—' : Number(x).toFixed(d);
const fDelta = (d, lowerBetter=false, digits=3) => {
  if(d==null) return '';
  const good = lowerBetter ? d < -1e-6 : d > 1e-6;
  const bad = lowerBetter ? d > 1e-6 : d < -1e-6;
  const cls = good ? 'up' : (bad ? 'dn' : '');
  return `<span class="${cls}">(${d>=0?'+':''}${d.toFixed(digits)})</span>`;
};
let curScene = DB.scene_order[0], duoMode = 'faces';

const PRESETS = [
  ['1 vs 2：AB超分给Qwen净效应', ARMS[0], ARMS[1]],
  ['2 vs 3：AB超分 vs 双LoRA', ARMS[1], ARMS[2]],
  ['1 vs 4：原生FaceID(无SR)', ARMS[0], ARMS[3]],
  ['4 vs 6：超分仅给Adapter', ARMS[3], ARMS[5]],
  ['5 vs 6：SR全给 vs 仅给Adapter', ARMS[4], ARMS[5]],
  ['2 vs 5：AB超分 + 原生FaceID', ARMS[1], ARMS[4]],
];

function mkBtns(id, items, active, fn){
  el(id).replaceChildren();
  for(const [k, label] of items){
    const b = document.createElement('button');
    b.textContent = label;
    b.setAttribute('aria-pressed', k === active);
    b.onclick = () => fn(k);
    el(id).append(b);
  }
}

function faceCard(sc, key, pIdx){
  const item = sc.faces[pIdx][key];
  if(key === 'src' || key === 'sr' || key === 'target'){
    const t = key==='src' ? '源脸' : (key==='sr' ? 'Kandinsky SR' : '目标脸(离线)');
    const sub = key==='sr' ? `对源余弦 ${fmt(item.cos_orig)}<br>Sharp ${fmt(item.sharp,0)}` :
                (key==='target' ? `W ${fmt(item.w600k)}` : '身份参考');
    return `<figure><figcaption>${t}</figcaption><a href="${item.link}" target="_blank"><img src="${item.thumb}" alt="${t}"></a><div class="meta">${sub}</div></figure>`;
  }
  const base = sc.faces[pIdx][ARMS[0]];
  const isBase = key === ARMS[0];
  const dg = (!isBase && item.glint!=null && base.glint!=null) ? item.glint - base.glint : null;
  const dw = (!isBase && item.w600k!=null && base.w600k!=null) ? item.w600k - base.w600k : null;
  const dn = (!isBase && item.nme!=null && base.nme!=null) ? item.nme - base.nme : null;
  const hl = (key===el('selL').value || key===el('selR').value) ? 'hl' : '';
  return `<figure class="${hl}"><figcaption>${DB.arm_short[key]}</figcaption>
    <a href="${item.link}" target="_blank"><img src="${item.thumb}" alt="${key}"></a>
    <div class="meta">G ${fmt(item.glint)} ${fDelta(dg)}<br>W ${fmt(item.w600k)} ${fDelta(dw)}<br>NME ${fmt(item.nme,4)} ${fDelta(dn,true,4)}<br>Sharp ${fmt(item.sharpness,1)}</div></figure>`;
}

function fullCard(sc, key){
  const im = sc.images[key];
  const hl = (key===el('selL').value || key===el('selR').value) ? 'hl' : '';
  const badge = im.person_count===1 ? '<span class="badge ok">2人</span>' : `<span class="badge err">检出${im.detections}人</span>`;
  return `<figure class="${hl}"><figcaption><span>${key}</span>${badge}</figcaption>
    <a href="${im.link}" target="_blank"><img src="${im.link}" alt="${key}"></a>
    <div class="meta">Pose ${fmt(im.pose,4)} · Hands ${fmt(im.hands,3)} (手势 ${fmt(im.hands_gesture,3)}) · BG L1 ${fmt(im.bg_l1,4)}<br>G [${fmt(im.glint[0])}, ${fmt(im.glint[1])}] · W [${fmt(im.w600k[0])}, ${fmt(im.w600k[1])}]</div></figure>`;
}

function drawDuo(){
  const sc = DB.cases[curScene];
  for(const [pane, sel] of [['paneL','selL'],['paneR','selR']]){
    const k = el(sel).value;
    el(pane).innerHTML = duoMode==='full' ? fullCard(sc, k) : `<div class="duo-faces">${faceCard(sc, k, 0)}${faceCard(sc, k, 1)}</div>`;
  }
}

function draw(){
  const sc = DB.cases[curScene];
  mkBtns('sceneBtns', DB.scene_order.map(k => [k, `${k} (${DB.cases[k].pair_id})`]), curScene, k => { curScene = k; draw(); });
  mkBtns('duoModeBtns', [['faces','脸部裁剪 (P1 + P2)'],['full','整图对比']], duoMode, k => { duoMode = k; drawDuo(); });
  el('sceneInfo').textContent = `场景 ${curScene}（${sc.pair_id}，验证集）· 源图原脸宽 ${sc.raw_widths.join(' / ')} px，576×768 画布脸宽 ${sc.canvas_widths.join(' / ')} px · SR 对齐清晰度 ${sc.sr_sharp_text} · SR 对原图余弦 ${sc.sr_cos_text}`;
  const showTgt = el('showTgt').checked;
  el('refStrip').innerHTML =
    `<figure><figcaption>源图 (Source A)</figcaption><a href="${sc.refs.src}" target="_blank"><img src="${sc.refs.src}"></a></figure>` +
    `<figure><figcaption>合并目标骨架 (Pose)</figcaption><a href="${sc.refs.pose}" target="_blank"><img src="${sc.refs.pose}"></a></figure>` +
    `<figure><figcaption>A 面部超分 256² (左)</figcaption><a href="${sc.refs.sr_a}" target="_blank"><img src="${sc.refs.sr_a}"></a></figure>` +
    `<figure><figcaption>B 面部超分 256² (右)</figcaption><a href="${sc.refs.sr_b}" target="_blank"><img src="${sc.refs.sr_b}"></a></figure>` +
    (showTgt ? `<figure><figcaption>离线目标原图</figcaption><a href="${sc.refs.tgt}" target="_blank"><img src="${sc.refs.tgt}"></a></figure>` : '');

  el('fullGrid').innerHTML = ARMS.map(k => fullCard(sc, k)).join('');
  const fOrder = ['src','sr', ...(showTgt ? ['target'] : []), ...ARMS];
  el('faceRow0').style.gridTemplateColumns = `repeat(${fOrder.length},minmax(0,1fr))`;
  el('faceRow1').style.gridTemplateColumns = `repeat(${fOrder.length},minmax(0,1fr))`;
  el('faceRow0').innerHTML = fOrder.map(k => faceCard(sc, k, 0)).join('');
  el('faceRow1').innerHTML = fOrder.map(k => faceCard(sc, k, 1)).join('');

  el('sceneTable').innerHTML = ARMS.map(k => {
    const im = sc.images[k], p0 = sc.faces[0][k], p1 = sc.faces[1][k];
    const hl = (k===el('selL').value || k===el('selR').value) ? 'hl' : '';
    return `<tr class="${hl}"><td>${k}</td><td>${fmt(p0.glint)}</td><td>${fmt(p1.glint)}</td><td>${fmt(p0.w600k)}</td><td>${fmt(p1.w600k)}</td><td>${fmt(p0.nme,4)}</td><td>${fmt(p1.nme,4)}</td><td>${fmt(im.pose,4)}</td><td>${fmt(im.hands,3)}</td><td>${im.person_count===1?'是':'否('+im.detections+')'}</td><td>${fmt(im.bg_l1,4)}</td></tr>`;
  }).join('');

  el('globalTable').innerHTML = ARMS.map(k => {
    const s = DB.global[k];
    return `<tr><td>${k}</td><td>${fmt(s.glint_mean,4)} (${s.glint_n}/4)</td><td>${fmt(s.w600k_mean,4)} (${s.w600k_n}/4)</td><td>${fmt(s.w600k_cross_mean,4)}</td><td>${fmt(s.nme_mean,4)}</td><td>${fmt(s.sharpness_mean,1)}</td><td>${fmt(s.pose_mean,4)}</td><td>${fmt(s.hands_mean,4)}</td><td>${fmt(s.hands_gesture_mean,4)}</td><td>${s.dual_count}/2</td><td>${fmt(s.bg_l1_mean,4)}</td></tr>`;
  }).join('');
  drawDuo();
}

el('presetBtns').replaceChildren();
for(const [label, l, r] of PRESETS){
  const b = document.createElement('button');
  b.textContent = label;
  b.onclick = () => { el('selL').value = l; el('selR').value = r; draw(); };
  el('presetBtns').append(b);
}
for(const id of ['selL','selR']){
  for(const a of ARMS) el(id).add(new Option(a, a));
  el(id).onchange = draw;
}
el('selL').value = ARMS[0];
el('selR').value = ARMS[1];
el('showTgt').onchange = draw;
draw();
</script></html>"""


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def crop_box(image: Image.Image, box: list[float]) -> Image.Image:
    x, y, r, b = box[:4]
    size = round(max(r - x, b - y) * 1.6)
    x0, y0 = round((x + r - size) / 2), round((y + b - size) / 2)
    return image.crop((x0, y0, x0 + size, y0 + size))


def safe_mean(vals):
    v = [x for x in vals if x is not None]
    return statistics.mean(v) if v else None


def main(exp_dir: Path) -> None:
    data_dir = exp_dir / "data"
    input_dir = exp_dir / "input"
    out_dir = exp_dir / "output"
    scenes_meta = json.loads((data_dir / "scenes.json").read_text(encoding="utf-8"))
    fid_meta = json.loads((data_dir / "sr_faceid_summary.json").read_text(encoding="utf-8"))
    all_recs = json.loads((out_dir / "all_results.json").read_text(encoding="utf-8"))
    assert len(all_recs) == 12, f"Expected 12 records, got {len(all_recs)}"

    rec_map = {(r["scene"], r["arm"]): r for r in all_recs}
    people_rows = []
    image_rows = []
    cases_db = {}
    sheets_dir = out_dir / "sheets"
    sheets_dir.mkdir(exist_ok=True)

    for scene_name, info in scenes_meta["scenes"].items():
        sc_in = input_dir / scene_name
        sc_out = out_dir / scene_name
        scene_refs = json.loads((sc_out / "scene_refs.json").read_text(encoding="utf-8"))
        noises = set()

        src_p = sc_in / "src_canvas.png"
        pose_p = sc_in / "pose_combined.png"
        tgt_p = sc_in / "tgt_canvas.png"
        sr_a_p = sc_in / "A_face_sr256.png"
        sr_b_p = sc_in / "B_face_sr256.png"

        src_boxes = [f["box"] for f in info["canvas_source_faces_lr"]]
        tgt_boxes = [f["box"] for f in info["canvas_target_faces_lr"]]

        faces_db = [{}, {}]
        crop_paths = [{}, {}]
        images_db = {}

        for pi in range(2):
            def save_crop(key, img_p, box_use=None, **extra):
                rel = Path("crops") / scene_name / f"p{pi+1}-{key}.png"
                dst = out_dir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                with Image.open(img_p) as im:
                    out_im = crop_box(im.convert("RGB"), box_use) if box_use is not None else im.convert("RGB")
                    out_im.save(dst, format="PNG")
                crop_paths[pi][key] = dst
                faces_db[pi][key] = {
                    "thumb": rel.as_posix(),
                    "link": "../" + img_p.relative_to(exp_dir).as_posix() if img_p.is_relative_to(input_dir) else img_p.relative_to(out_dir).as_posix(),
                    **extra,
                }

            save_crop("src", src_p, src_boxes[pi])
            save_crop(
                "sr",
                sr_a_p if pi == 0 else sr_b_p,
                None,
                cos_orig=fid_meta[scene_name]["cos_matrix"][pi][pi],
                sharp=fid_meta[scene_name]["sr_sharpness"][pi],
            )
            save_crop(
                "target",
                tgt_p,
                tgt_boxes[pi],
                w600k=scene_refs["target_w600k_rows"][pi]["score"],
            )

        for arm in ARM_ORDER:
            rec = rec_map[(scene_name, arm)]
            png_p = sc_out / f"{arm}.png"
            assert sha256(png_p) == rec["sha256"], f"SHA mismatch {scene_name}/{arm}"
            noises.add(rec["noise"])
            if arm == "3_基线加双面部LoRA":
                assert rec["lora_modules"] == 176
            else:
                assert rec["lora_modules"] == 0
            if rec["faceid_on"]:
                st = rec["branch_stats"]
                assert st["face"]["actual"] > 0
                for bk, bv in st.items():
                    if bk != "face":
                        assert bv["actual"] == 0.0

            d = rec["detail"]
            rw = rec["rewards"]
            wr = rec["w600k_rows"]
            img_entry = {
                "scene": scene_name,
                "pair_id": info["pair_id"],
                "arm": arm,
                "pose": rw.get("pose"),
                "pck_002": d.get("pck_002"),
                "hands": rw.get("hands"),
                "hands_gesture": d.get("hands_gesture"),
                "hands_placement": d.get("hands_placement"),
                "person_count": rw.get("person_count"),
                "detections": d.get("detections"),
                "layout": rw.get("layout"),
                "binding": rw.get("binding"),
                "bg_l1": d.get("source_background_l1"),
                "bg_reward": rw.get("background"),
                "glint": d["id_cosine"],
                "w600k": [x["score"] for x in wr],
                "sha256": rec["sha256"],
                "link": png_p.relative_to(out_dir).as_posix(),
            }
            image_rows.append({k: v for k, v in img_entry.items() if k not in ("glint", "w600k", "link")})
            images_db[arm] = img_entry

            for pi in range(2):
                glint_v = d["id_cosine"][pi]
                w_v = wr[pi]["score"]
                w_x = wr[pi]["cross"]
                nme_v = wr[pi]["nme"]
                sh_v = wr[pi]["sharpness"]
                people_rows.append({
                    "scene": scene_name,
                    "pair_id": info["pair_id"],
                    "person": pi + 1,
                    "arm": arm,
                    "glint": glint_v,
                    "w600k": w_v,
                    "w600k_cross": w_x,
                    "nme": nme_v,
                    "sharpness": sh_v,
                    "pose": rw.get("pose"),
                    "hands": rw.get("hands"),
                    "person_count": rw.get("person_count"),
                    "bg_l1": d.get("source_background_l1"),
                    "sha256": rec["sha256"],
                })
                rel = Path("crops") / scene_name / f"p{pi+1}-{arm}.png"
                dst = out_dir / rel
                with Image.open(png_p) as im:
                    crop_box(im.convert("RGB"), tgt_boxes[pi]).save(dst, format="PNG")
                crop_paths[pi][arm] = dst
                faces_db[pi][arm] = {
                    "thumb": rel.as_posix(),
                    "link": png_p.relative_to(out_dir).as_posix(),
                    "glint": glint_v,
                    "w600k": w_v,
                    "w600k_cross": w_x,
                    "nme": nme_v,
                    "sharpness": sh_v,
                }

        assert len(noises) == 1, f"Noise mismatch in {scene_name}"

        # Build full-image audit sheet (4x2: Src, Pose, Arms 1..6)
        pw, ph, hdr, pad = 360, 480, 38, 10
        panels = [("Source A", src_p, None), ("Pose", pose_p, None)] + [
            (ARM_SHORT[a], sc_out / f"{a}.png", a) for a in ARM_ORDER
        ]
        canvas = Image.new("RGB", (4 * (pw + pad) + pad, 2 * (ph + hdr + pad) + pad), (245, 244, 240))
        draw = ImageDraw.Draw(canvas)
        for idx, (lbl, p, arm_k) in enumerate(panels):
            r, c = divmod(idx, 4)
            x0, y0 = pad + c * (pw + pad), pad + r * (ph + hdr + pad)
            with Image.open(p) as im:
                canvas.paste(im.convert("RGB").resize((pw, ph), Image.Resampling.BICUBIC), (x0, y0 + hdr))
            line1 = f"{scene_name} | {lbl}"
            line2 = ""
            if arm_k:
                im_m = images_db[arm_k]
                g0 = "N" if im_m["glint"][0] is None else f"{im_m['glint'][0]:.2f}"
                g1 = "N" if im_m["glint"][1] is None else f"{im_m['glint'][1]:.2f}"
                w0 = "N" if im_m["w600k"][0] is None else f"{im_m['w600k'][0]:.2f}"
                w1 = "N" if im_m["w600k"][1] is None else f"{im_m['w600k'][1]:.2f}"
                line2 = f"P:{im_m['pose']:.3f} H:{(im_m['hands'] or 0):.2f} BG:{im_m['bg_l1']:.3f} D:{im_m['detections']} G:{g0}/{g1} W:{w0}/{w1}"
            draw.text((x0 + 4, y0 + 2), line1, fill=(20, 35, 33))
            if line2:
                draw.text((x0 + 4, y0 + 18), line2, fill=(60, 72, 68))
        canvas.save(sheets_dir / f"{scene_name}-整图对照.png")

        # Build face-crop audit sheet (9 cols x 2 rows)
        fw, fh, fhdr, fpad = 192, 192, 48, 8
        cols = ["src", "sr", "target"] + ARM_ORDER
        fcan = Image.new("RGB", (len(cols) * (fw + fpad) + fpad, 2 * (fh + fhdr + fpad) + fpad), (245, 244, 240))
        fdr = ImageDraw.Draw(fcan)
        for pi in range(2):
            for ci, k in enumerate(cols):
                x0, y0 = fpad + ci * (fw + fpad), fpad + pi * (fh + fhdr + fpad)
                with Image.open(crop_paths[pi][k]) as im:
                    fcan.paste(im.convert("RGB").resize((fw, fh), Image.Resampling.BICUBIC), (x0, y0 + fhdr))
                fm = faces_db[pi][k]
                short = ARM_SHORT.get(k, k)
                fdr.text((x0 + 2, y0 + 2), f"P{pi+1} {short[:18]}", fill=(20, 35, 33))
                if k in ARM_ORDER:
                    g = "None" if fm["glint"] is None else f"{fm['glint']:.3f}"
                    w = "None" if fm["w600k"] is None else f"{fm['w600k']:.3f}"
                    n = "-" if fm["nme"] is None else f"{fm['nme']:.3f}"
                    fdr.text((x0 + 2, y0 + 18), f"G:{g} W:{w}", fill=(20, 35, 33))
                    fdr.text((x0 + 2, y0 + 34), f"NME:{n} S:{(fm['sharpness'] or 0):.0f}", fill=(75, 85, 82))
        fcan.save(sheets_dir / f"{scene_name}-脸部对照.png")

        cases_db[scene_name] = {
            "pair_id": info["pair_id"],
            "raw_widths": [round(f["box"][2] - f["box"][0], 1) for f in info["raw_source_faces_lr"]],
            "canvas_widths": [round(f["box"][2] - f["box"][0], 1) for f in info["canvas_source_faces_lr"]],
            "sr_sharp_text": f"{fid_meta[scene_name]['orig_sharpness']} -> {fid_meta[scene_name]['sr_sharpness']}",
            "sr_cos_text": str([round(fid_meta[scene_name]["cos_matrix"][i][i], 4) for i in range(2)]),
            "refs": {
                "src": "../" + src_p.relative_to(exp_dir).as_posix(),
                "pose": "../" + pose_p.relative_to(exp_dir).as_posix(),
                "tgt": "../" + tgt_p.relative_to(exp_dir).as_posix(),
                "sr_a": "../" + sr_a_p.relative_to(exp_dir).as_posix(),
                "sr_b": "../" + sr_b_p.relative_to(exp_dir).as_posix(),
            },
            "images": images_db,
            "faces": faces_db,
        }

    # Global per-arm summary across both scenes
    global_summary = {}
    for arm in ARM_ORDER:
        pa = [r for r in people_rows if r["arm"] == arm]
        ia = [r for r in image_rows if r["arm"] == arm]
        global_summary[arm] = {
            "glint_n": sum(r["glint"] is not None for r in pa),
            "glint_mean": safe_mean([r["glint"] for r in pa]),
            "w600k_n": sum(r["w600k"] is not None for r in pa),
            "w600k_mean": safe_mean([r["w600k"] for r in pa]),
            "w600k_cross_mean": safe_mean([r["w600k_cross"] for r in pa]),
            "nme_mean": safe_mean([r["nme"] for r in pa]),
            "sharpness_mean": safe_mean([r["sharpness"] for r in pa]),
            "pose_mean": safe_mean([r["pose"] for r in ia]),
            "hands_mean": safe_mean([r["hands"] for r in ia]),
            "hands_gesture_mean": safe_mean([r["hands_gesture"] for r in ia]),
            "dual_count": sum(r["person_count"] == 1.0 for r in ia),
            "bg_l1_mean": safe_mean([r["bg_l1"] for r in ia]),
        }

    with (out_dir / "people.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(people_rows[0].keys()))
        w.writeheader()
        w.writerows(people_rows)
    with (out_dir / "images.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(image_rows[0].keys()))
        w.writeheader()
        w.writerows(image_rows)
    (out_dir / "summary.json").write_text(
        json.dumps({"global": global_summary, "people": people_rows, "images": image_rows}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    payload = {
        "scene_order": list(scenes_meta["scenes"].keys()),
        "arm_order": ARM_ORDER,
        "arm_short": ARM_SHORT,
        "cases": cases_db,
        "global": global_summary,
    }
    html = PAGE.replace("DATA_HERE", json.dumps(payload, allow_nan=False, ensure_ascii=False))
    (out_dir / "index.html").write_text(html, encoding="utf-8")

    # Print clean summary table
    print("\n================ TWO-SCENE SUMMARY ================")
    print(f"{'组别':<34} {'Glint(n)':<12} {'w600k(n)':<12} {'NME':<8} {'Sharp':<7} {'Pose':<7} {'Hands':<7} {'Gest':<7} {'2Det':<5} {'BG_L1':<7}")
    for arm in ARM_ORDER:
        s = global_summary[arm]
        print(
            f"{arm:<34} "
            f"{(s['glint_mean'] or 0):.4f}({s['glint_n']})    "
            f"{(s['w600k_mean'] or 0):.4f}({s['w600k_n']})    "
            f"{(s['nme_mean'] or 0):.4f}   "
            f"{(s['sharpness_mean'] or 0):>6.1f}  "
            f"{(s['pose_mean'] or 0):.4f}  "
            f"{(s['hands_mean'] or 0):.4f}  "
            f"{(s['hands_gesture_mean'] or 0):.4f}  "
            f"{s['dual_count']}/2   "
            f"{(s['bg_l1_mean'] or 0):.4f}"
        )
    print(f"\nWrote {out_dir / 'index.html'} and 4 inspection sheets in {sheets_dir}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
