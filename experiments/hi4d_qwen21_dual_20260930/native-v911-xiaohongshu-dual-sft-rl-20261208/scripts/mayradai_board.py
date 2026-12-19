"""Interactive local comparison board and visual audit sheets for Mayradai dual-LoRA ablation."""
from pathlib import Path
import json
import sys
from PIL import Image, ImageDraw

from face_review import crop, read

CASES = [
    ("grass", "草地牵手", "train", "a", "a"),
    ("table", "餐桌近景", "val", "a", "a"),
    ("heart", "双人比心", "val", "a", "d"),
    ("overlap", "并肩交叠", "val", "b", "b"),
    ("open", "草地展开", "val", "b", "b"),
]
ARMS = [
    ("plain-f1", "A · plain-f1", "Q=0, ID=0, 原生FaceID=1"),
    ("quality-f1", "B · quality-f1", "Q=1, ID=0, 原生FaceID=1"),
    ("both-f1", "C · both-f1", "Q=1, ID=0.6, 原生FaceID=1"),
    ("plain-f0", "D · plain-f0", "Q=0, ID=0, 原生FaceID=0"),
    ("quality-f0", "E · quality-f0", "Q=1, ID=0, 原生FaceID=0"),
    ("both-f0", "F · both-f0", "Q=1, ID=0.6, 原生FaceID=0"),
]

PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Mayradai Quality + ID LoRA 双人消融对照 · U100</title>
<style>
:root{--bg:#f6f5f0;--card:#fff;--ink:#1f3331;--muted:#596864;--line:#ced6cf;--accent:#1b4d46;--good:#0f6b4b;--bad:#a83232;--warn:#9a5b00}
*{box-sizing:border-box}
body{max-width:1380px;background:var(--bg);color:var(--ink);margin:20px auto;padding:0 18px 48px;font:14px/1.6 system-ui,-apple-system,sans-serif}
a{color:#0c665c;text-decoration:none}a:hover{text-decoration:underline}
h1{font-size:26px;margin:4px 0 8px}h2{font-size:19px;margin:28px 0 10px;border-bottom:1px solid var(--line);padding-bottom:4px}h3{font-size:15px;margin:14px 0 6px}
header,nav,.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap}header{justify-content:space-between}
button,select{font:inherit;padding:6px 12px;border-radius:4px;border:1px solid #aeb8af;color:inherit;background:#fff;cursor:pointer}
button[aria-pressed=true]{color:#fff;background:var(--accent);border-color:var(--accent)}
#top{position:sticky;top:0;z-index:20;background:#f6f5f0f5;padding:10px 0;border-block:1px solid var(--line);justify-content:space-between}
.tag{display:inline-block;padding:1px 6px;border-radius:3px;font-size:12px;font-weight:600;background:#e4ece8;color:var(--accent)}
.tag.val{background:#e2ecf5;color:#1b4973}.tag.train{background:#efe7d6;color:#7a5310}
.badge{display:inline-block;padding:1px 6px;border-radius:3px;font-size:11px;font-weight:600;margin-right:4px}
.badge.err{background:#f8e2e2;color:var(--bad)}.badge.ok{background:#e1f2eb;color:var(--good)}.badge.warn{background:#fbf0d9;color:var(--warn)}
.refs{display:grid;grid-template-columns:repeat(3,minmax(0,220px));gap:12px;margin:12px 0}
.full-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin:12px 0}
.face-grid{display:grid;grid-template-columns:repeat(8,minmax(0,1fr));gap:8px;margin:8px 0 14px}
figure{margin:0;background:var(--card);border:1px solid var(--line);border-radius:6px;padding:8px;min-width:0}
figure.hl{border:2px solid var(--accent);box-shadow:0 2px 8px rgba(27,77,70,.12)}
figure img{display:block;width:100%;border-radius:3px;background:#ecebe6}
figcaption{font-weight:600;font-size:13px;margin:0 0 5px;display:flex;justify-content:space-between;align-items:center;gap:4px}
.meta{font-size:12px;color:var(--muted);font-variant-numeric:tabular-nums;margin-top:5px;line-height:1.45}
.up{color:var(--good);font-weight:600}.dn{color:var(--bad);font-weight:600}
.duo{display:grid;grid-template-columns:1fr 1fr;gap:14px;max-width:1040px;margin:10px 0}
.duo select{width:100%;margin-bottom:8px}
.duo-faces{display:grid;grid-template-columns:1fr 1fr;gap:8px}
table{border-collapse:collapse;width:100%;background:var(--card);border:1px solid var(--line);font-size:13px;font-variant-numeric:tabular-nums;white-space:nowrap}
th,td{padding:6px 8px;border-bottom:1px solid #e0e6e0;text-align:right}
th:first-child,td:first-child{text-align:left}thead th{background:#edf2ee;font-weight:600}
tr.hl td{background:#e7f1ec}
.note{font-size:13px;color:var(--muted);margin:6px 0}
.hidden{display:none}
@media(max-width:960px){.full-grid{grid-template-columns:repeat(2,minmax(0,1fr))}.face-grid{grid-template-columns:repeat(4,minmax(0,1fr))}.duo{grid-template-columns:1fr}}
</style>
<header>
  <small>V9.1.1 U100 / 40 步 ODE / seed 42 / 576×768 / 5 组双人 × 6 配置 = 30 图 60 脸位</small>
  <nav>
    <a href="verified-20261219T145906Z/people.csv">逐人 CSV</a>
    <a href="images.csv">逐图 CSV</a>
    <a href="audit.json">完整审计 JSON</a>
    <a href="../face-audit-20261219T1243Z/index.html">上轮 FaceID 排查页</a>
  </nav>
</header>
<h1>Mayradai Quality + ID LoRA 双人推理消融对照</h1>
<p class="note">固定 U100（Body/PoseLink/Interaction=1，Hand=0.25）与 4Ref 提示；交叉比较外部 LoRA（plain=0/0、quality=1/0、both=1/0.6）与原生 FaceID 开关（f1=开、f0=关）。所有脸部裁剪沿用上轮锁定 SCRFD 框、同尺度放大、无增强或锐化；点击图片查看原图。</p>

<nav id="top">
  <div class="row" id="sceneBtns"></div>
  <div class="row">
    <label><input type="checkbox" id="showTgt"> 显示离线目标原图（不参与生成）</label>
  </div>
</nav>

<p id="sceneInfo" class="note"></p>
<div class="refs" id="refStrip"></div>

<h2>1. 六组整图对比（上排：原生 FaceID 开 A/B/C · 下排：原生 FaceID 关 D/E/F）</h2>
<div class="full-grid" id="fullGrid"></div>

<h2>2. 同尺度逐人脸部裁剪（按目标图从左到右排列）</h2>
<p class="note">括号内增量为相对同 FaceID 状态下 plain 基线（A 或 D）的变化。G=GlintR100（↑），W=独立 w600k_r50（↑），NME=五点误差（↓），Sharp=拉普拉斯清晰度（不等同自然度）。</p>
<h3>人物 1</h3>
<div class="face-grid" id="faceRow0"></div>
<h3>人物 2</h3>
<div class="face-grid" id="faceRow1"></div>

<h2>3. 自由双图对比（默认 F · both-f0 对比 D · plain-f0）</h2>
<div class="row" id="duoModeBtns"></div>
<div class="duo">
  <div><select id="selL" aria-label="左配置"></select><div id="paneL"></div></div>
  <div><select id="selR" aria-label="右配置"></select><div id="paneR"></div></div>
</div>

<h2>4. 当前场景逐配置明细</h2>
<div style="overflow:auto"><table>
<thead><tr><th>配置</th><th>P1 Glint</th><th>P2 Glint</th><th>P1 w600k</th><th>P2 w600k</th><th>P1 NME</th><th>P2 NME</th><th>Pose</th><th>Hands</th><th>2人检出</th><th>BG L1 ↓</th><th>异常</th></tr></thead>
<tbody id="sceneTable"></tbody>
</table></div>

<h2>5. 全局汇总（验证集 4 对 vs 全部 5 对，图级指标已按图去重）</h2>
<div class="row" id="subsetBtns"></div>
<div style="overflow:auto;margin-top:8px"><table>
<thead><tr><th>配置</th><th>Glint 均值 (n)</th><th>w600k 均值 (n)</th><th>w600k 跨人</th><th>五点 NME ↓</th><th>Sharp</th><th>Pose ↑</th><th>有效 Hands ↑</th><th>局部手势 ↑</th><th>双人检出</th><th>Source A BG L1 ↓</th></tr></thead>
<tbody id="globalTable"></tbody>
</table></div>

<h3>配对变化（同人脸 / 同场景配对）</h3>
<div style="overflow:auto"><table>
<thead><tr><th>配对对比</th><th>Glint Δ (中位 / 胜负)</th><th>w600k Δ (中位 / 胜负)</th><th>NME Δ ↓ (改善)</th><th>Pose Δ</th><th>有效 Hands Δ</th><th>BG L1 Δ ↓</th></tr></thead>
<tbody id="pairedTable"></tbody>
</table></div>

<h2>6. 异常与漏检清单（全部 30 图）</h2>
<div style="overflow:auto"><table>
<thead><tr><th>场景</th><th>配置</th><th>异常项</th><th>Glint [P1,P2]</th><th>w600k [P1,P2]</th><th>w600k 跨人</th><th>Pose</th><th>BG L1</th></tr></thead>
<tbody id="anomTable"></tbody>
</table></div>

<script>
const DB = DATA_HERE;
const ARMS = ['plain-f1','quality-f1','both-f1','plain-f0','quality-f0','both-f0'];
const ARM_META = {
  'plain-f1':{code:'A',label:'A · plain-f1',base:'plain-f1'},
  'quality-f1':{code:'B',label:'B · quality-f1',base:'plain-f1'},
  'both-f1':{code:'C',label:'C · both-f1',base:'plain-f1'},
  'plain-f0':{code:'D',label:'D · plain-f0',base:'plain-f0'},
  'quality-f0':{code:'E',label:'E · quality-f0',base:'plain-f0'},
  'both-f0':{code:'F',label:'F · both-f0',base:'plain-f0'},
};
const el = id => document.getElementById(id);
const fmt = (x,d=3) => x==null ? '—' : Number(x).toFixed(d);
const fDelta = (d, lowerBetter=false, digits=3) => {
  if(d==null) return '';
  const good = lowerBetter ? d < -1e-6 : d > 1e-6;
  const bad = lowerBetter ? d > 1e-6 : d < -1e-6;
  const cls = good ? 'up' : (bad ? 'dn' : '');
  return `<span class="${cls}">(${d>=0?'+':''}${d.toFixed(digits)})</span>`;
};

let curCase = 'overlap', duoMode = 'faces', curSubset = 'val_4';

function mkBtns(container, items, active, onClick){
  el(container).replaceChildren();
  for(const [k, label] of items){
    const b = document.createElement('button');
    b.textContent = label;
    b.setAttribute('aria-pressed', k === active);
    b.onclick = () => onClick(k);
    el(container).append(b);
  }
}

function renderFaceCard(sc, armKey, pIdx){
  const item = sc.faces[pIdx][armKey];
  if(armKey === 'src' || armKey === 'target'){
    const title = armKey === 'src' ? '源脸' : '目标脸(离线)';
    const sub = armKey === 'target' ? `G ${fmt(item.glint)} · W ${fmt(item.w600k)}` : '身份参考';
    return `<figure><figcaption>${title}</figcaption><a href="${item.link}" target="_blank"><img src="${item.thumb}" alt="${title}"></a><div class="meta">${sub}</div></figure>`;
  }
  const meta = ARM_META[armKey];
  const baseItem = sc.faces[pIdx][meta.base];
  const isBase = armKey === meta.base;
  const dg = (!isBase && item.glint!=null && baseItem.glint!=null) ? item.glint - baseItem.glint : null;
  const dw = (!isBase && item.w600k!=null && baseItem.w600k!=null) ? item.w600k - baseItem.w600k : null;
  const dn = (!isBase && item.nme!=null && baseItem.nme!=null) ? item.nme - baseItem.nme : null;
  const warn = (item.glint==null ? '<span class="badge err">G漏</span>' : '') +
               (item.w600k_cross!=null && item.w600k!=null && item.w600k_cross>=item.w600k ? '<span class="badge err">跨≥自</span>' : '');
  const hl = (armKey === el('selL').value || armKey === el('selR').value) ? 'hl' : '';
  return `<figure class="${hl}"><figcaption><span>${meta.code} · ${armKey.replace('-f',' f')}</span>${warn}</figcaption>
    <a href="${item.link}" target="_blank"><img src="${item.thumb}" alt="${armKey}"></a>
    <div class="meta">G ${fmt(item.glint)} ${fDelta(dg)}<br>W ${fmt(item.w600k)} ${fDelta(dw)}<br>NME ${fmt(item.nme,4)} ${fDelta(dn,true,4)}<br>Sharp ${fmt(item.sharpness,1)}</div></figure>`;
}

function renderFullCard(sc, armKey){
  const im = sc.images[armKey];
  const meta = ARM_META[armKey];
  const hl = (armKey === el('selL').value || armKey === el('selR').value) ? 'hl' : '';
  const badges = im.flags.length
    ? im.flags.map(f => `<span class="badge err">${f}</span>`).join('')
    : '<span class="badge ok">正常</span>';
  return `<figure class="${hl}"><figcaption><span>${meta.label}</span><span>${badges}</span></figcaption>
    <a href="${im.link}" target="_blank"><img src="${im.link}" alt="${armKey}"></a>
    <div class="meta">Pose ${fmt(im.pose,4)} · Hands ${fmt(im.hands,3)} (手势 ${fmt(im.hands_gesture,3)}) · 检出 ${im.detections}人<br>BG L1 ${fmt(im.bg_l1,4)} · Binding ${fmt(im.binding,3)}</div></figure>`;
}

function renderDuoPane(targetId, armKey){
  const sc = DB.cases[curCase];
  if(duoMode === 'full'){
    el(targetId).innerHTML = renderFullCard(sc, armKey);
  } else {
    el(targetId).innerHTML = `<div class="duo-faces">${renderFaceCard(sc, armKey, 0)}${renderFaceCard(sc, armKey, 1)}</div>`;
  }
}

function drawDuo(){
  renderDuoPane('paneL', el('selL').value);
  renderDuoPane('paneR', el('selR').value);
}

function drawScene(){
  const sc = DB.cases[curCase];
  mkBtns('sceneBtns', DB.case_order.map(k => [k, `${DB.cases[k].title} (${DB.cases[k].split==='train'?'训练':'验证'})`]), curCase, k => { curCase = k; drawAll(); });
  mkBtns('duoModeBtns', [['faces','脸部裁剪 (P1 + P2)'],['full','整图对比']], duoMode, k => { duoMode = k; drawDuo(); });
  el('sceneInfo').innerHTML = `<span class="tag ${sc.split}">${sc.split==='train'?'训练集':'验证集'}</span> 场景 <b>${sc.title}</b>（${curCase}）· 目标脸框宽 ${sc.face_widths.join(' px / ')} px · 有效手部 ${sc.eligible_hands}/4，有效手势 ${sc.eligible_gestures}/4`;
  const showTgt = el('showTgt').checked;
  el('refStrip').innerHTML =
    `<figure><figcaption>源图 (Source A)</figcaption><a href="${sc.refs.src}" target="_blank"><img src="${sc.refs.src}" alt="源图"></a></figure>` +
    `<figure><figcaption>目标骨架 (DWPose/SDPose条件)</figcaption><a href="${sc.refs.pose}" target="_blank"><img src="${sc.refs.pose}" alt="目标骨架"></a></figure>` +
    (showTgt ? `<figure><figcaption>离线目标原图 (不入生成)</figcaption><a href="${sc.refs.tgt}" target="_blank"><img src="${sc.refs.tgt}" alt="目标原图"></a></figure>` : '');

  el('fullGrid').innerHTML = ARMS.map(a => renderFullCard(sc, a)).join('');
  const faceOrder = ['src', ...(showTgt ? ['target'] : []), ...ARMS];
  const cols = faceOrder.length;
  el('faceRow0').style.gridTemplateColumns = `repeat(${cols},minmax(0,1fr))`;
  el('faceRow1').style.gridTemplateColumns = `repeat(${cols},minmax(0,1fr))`;
  el('faceRow0').innerHTML = faceOrder.map(k => renderFaceCard(sc, k, 0)).join('');
  el('faceRow1').innerHTML = faceOrder.map(k => renderFaceCard(sc, k, 1)).join('');

  el('sceneTable').innerHTML = ARMS.map(a => {
    const im = sc.images[a], p0 = sc.faces[0][a], p1 = sc.faces[1][a];
    const hl = (a === el('selL').value || a === el('selR').value) ? 'hl' : '';
    return `<tr class="${hl}"><td>${ARM_META[a].label}</td><td>${fmt(p0.glint)}</td><td>${fmt(p1.glint)}</td><td>${fmt(p0.w600k)}</td><td>${fmt(p1.w600k)}</td><td>${fmt(p0.nme,4)}</td><td>${fmt(p1.nme,4)}</td><td>${fmt(im.pose,4)}</td><td>${fmt(im.hands,3)}</td><td>${im.person_count===1?'是':'否('+im.detections+')'}</td><td>${fmt(im.bg_l1,4)}</td><td>${im.flags.join('; ')||'—'}</td></tr>`;
  }).join('');
  drawDuo();
}

function drawGlobal(){
  mkBtns('subsetBtns', [['val_4','仅验证集 4 对（8 脸 / 4 图）'],['all_5','全部 5 对（10 脸 / 5 图）']], curSubset, k => { curSubset = k; drawGlobal(); });
  const sub = DB.audit[curSubset];
  el('globalTable').innerHTML = ARMS.map(a => {
    const s = sub.per_arm[a];
    const hl = (a === 'plain-f0' || a === 'both-f0') ? 'hl' : '';
    return `<tr class="${hl}"><td>${ARM_META[a].label}</td><td>${fmt(s.glint_mean,4)} (${s.glint_n}/${s.n_faces})</td><td>${fmt(s.w600k_mean,4)} (${s.w600k_n}/${s.n_faces})</td><td>${fmt(s.w600k_cross_mean,4)}</td><td>${fmt(s.nme_mean,4)}</td><td>${fmt(s.sharpness_mean,1)}</td><td>${fmt(s.pose_mean,4)}</td><td>${fmt(s.hands_elig_mean,4)} (${s.hands_elig_n})</td><td>${fmt(s.hands_gesture_elig_mean,4)}</td><td>${s.dual_detected_count}/${s.n_images}</td><td>${fmt(s.bg_l1_mean,4)}</td></tr>`;
  }).join('');

  el('pairedTable').innerHTML = Object.entries(sub.paired).map(([label, m]) => {
    const hl = label.includes('F - D') ? 'hl' : '';
    const g = m.glint, w = m.w600k, n = m.nme, p = m.pose, h = m.hands_elig, b = m.bg_l1;
    return `<tr class="${hl}"><td>${label}</td>
      <td>${fDelta(g.mean_delta,false,4)} / ${fmt(g.median_delta,4)} / ${g.wins}/${g.n}</td>
      <td>${fDelta(w.mean_delta,false,4)} / ${fmt(w.median_delta,4)} / ${w.wins}/${w.n}</td>
      <td>${fDelta(n.mean_delta,true,4)} (${n.wins}/${n.n})</td>
      <td>${fDelta(p.mean_delta,false,4)}</td>
      <td>${fDelta(h.mean_delta,false,4)}</td>
      <td>${fDelta(b.mean_delta,true,4)}</td></tr>`;
  }).join('');

  el('anomTable').innerHTML = DB.audit.anomalies.map(a =>
    `<tr><td>${DB.cases[a.case].title} (${a.split==='train'?'训':'验'})</td><td>${ARM_META[a.arm_id].label}</td><td style="text-align:left">${a.flags.join('；')}</td><td>${a.glint.map(x=>fmt(x)).join(' / ')}</td><td>${a.w600k.map(x=>fmt(x)).join(' / ')}</td><td>${a.w600k_cross.map(x=>fmt(x)).join(' / ')}</td><td>${fmt(a.pose,4)}</td><td>${fmt(a.bg_l1,4)}</td></tr>`
  ).join('');
}

function drawAll(){ drawScene(); drawGlobal(); }

for(const id of ['selL','selR']){
  for(const a of ARMS) el(id).add(new Option(ARM_META[a].label, a));
  el(id).onchange = drawScene;
}
el('selL').value = 'plain-f0';
el('selR').value = 'both-f0';
el('showTgt').onchange = drawScene;
drawAll();
</script></html>"""


def rel_url(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return "../" + path.relative_to(root.parent).as_posix()


def make_sheets(root: Path, case: str, title: str, ref_paths: dict, arm_paths: dict, face_crops: list, face_metrics: list, img_metrics: dict):
    sheets = root / "sheets"
    sheets.mkdir(exist_ok=True)

    # 1. Full image sheet: 4x2 grid (360x480 each + 32px header)
    pw, ph, hdr, pad = 360, 480, 36, 10
    grid = [
        ("Src", ref_paths["src"], ""),
        ("Pose", ref_paths["pose"], ""),
        ("A plain-f1", arm_paths["plain-f1"], "plain-f1"),
        ("B quality-f1", arm_paths["quality-f1"], "quality-f1"),
        ("C both-f1", arm_paths["both-f1"], "both-f1"),
        ("D plain-f0", arm_paths["plain-f0"], "plain-f0"),
        ("E quality-f0", arm_paths["quality-f0"], "quality-f0"),
        ("F both-f0", arm_paths["both-f0"], "both-f0"),
    ]
    canvas = Image.new("RGB", (4 * (pw + pad) + pad, 2 * (ph + hdr + pad) + pad), (245, 244, 240))
    draw = ImageDraw.Draw(canvas)
    for idx, (lbl, path, arm_key) in enumerate(grid):
        r, c = divmod(idx, 4)
        x0 = pad + c * (pw + pad)
        y0 = pad + r * (ph + hdr + pad)
        with Image.open(path) as im:
            canvas.paste(im.convert("RGB").resize((pw, ph), Image.Resampling.BICUBIC), (x0, y0 + hdr))
        txt = f"{case} | {lbl}"
        if arm_key:
            m = img_metrics[arm_key]
            txt += f" | P:{m['pose']:.3f} H:{(m['hands'] or 0):.2f} BG:{m['bg_l1']:.3f} D:{m['detections']}"
        draw.text((x0 + 4, y0 + 4), txt, fill=(20, 35, 33))
    canvas.save(sheets / f"{case}-full.png")

    # 2. Face crops sheet: 8 cols (Src, Tgt, A..F) x 2 rows (P1, P2) at 192x192
    fw, fh, fhdr, fpad = 192, 192, 46, 8
    cols = ["src", "target"] + [a[0] for a in ARMS]
    fcanvas = Image.new("RGB", (len(cols) * (fw + fpad) + fpad, 2 * (fh + fhdr + fpad) + fpad), (245, 244, 240))
    fdraw = ImageDraw.Draw(fcanvas)
    for pi in range(2):
        for ci, key in enumerate(cols):
            x0 = fpad + ci * (fw + fpad)
            y0 = fpad + pi * (fh + fhdr + fpad)
            with Image.open(root / face_crops[pi][key]) as im:
                fcanvas.paste(im.convert("RGB").resize((fw, fh), Image.Resampling.BICUBIC), (x0, y0 + fhdr))
            fm = face_metrics[pi][key]
            g = "None" if fm.get("glint") is None else f"{fm['glint']:.3f}"
            w = "None" if fm.get("w600k") is None else f"{fm['w600k']:.3f}"
            n = "-" if fm.get("nme") is None else f"{fm['nme']:.3f}"
            fdraw.text((x0 + 2, y0 + 2), f"P{pi+1} {key}", fill=(20, 35, 33))
            fdraw.text((x0 + 2, y0 + 18), f"G:{g} W:{w}", fill=(20, 35, 33))
            fdraw.text((x0 + 2, y0 + 32), f"NME:{n}", fill=(80, 90, 86))
    fcanvas.save(sheets / f"{case}-faces.png")


def main(old: Path, prior: Path, root: Path):
    audit = read(root / "audit.json")
    anom_map = {(a["case"], a["arm_id"]): a["flags"] for a in audit["anomalies"]}
    img_map = {(r["case"], r["arm_id"]): r for r in audit["images"]}
    ppl_map = {(r["case"], r["person"], r["arm_id"]): r for r in audit["people"]}

    cases_db = {}
    for case, title, split, shard, old_shard in CASES:
        check_data = read(prior / "inputs" / case / "check.json")
        boxes = check_data["boxes"]
        old_folder = old / old_shard / case
        ref_paths = {
            "src": old_folder / "src_image.png",
            "pose": old_folder / "pose.png",
            "tgt": old_folder / "tgt_image.png",
        }
        arm_paths = {arm_id: root / shard / case / f"{arm_id}.png" for arm_id, _, _ in ARMS}
        tgt_lm = read(prior / "landmarks" / case / "target.json")["rows"]

        faces_db = [{}, {}]
        face_crop_rel = [{}, {}]
        for i in range(2):
            def add_crop(key, img_path, is_src=False, glint=None, w600k=None, w600k_cross=None, nme=None, sharpness=None):
                box = boxes["src_image" if is_src else "tgt_image"][i]
                rel = Path("crops") / case / f"p{i+1}-{key}.png"
                dst = root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                with Image.open(img_path) as im:
                    crop(im, box).save(dst, format="PNG")
                face_crop_rel[i][key] = rel.as_posix()
                faces_db[i][key] = {
                    "thumb": rel.as_posix(),
                    "link": rel_url(img_path, root),
                    "glint": glint,
                    "w600k": w600k,
                    "w600k_cross": w600k_cross,
                    "nme": nme,
                    "sharpness": sharpness,
                }

            add_crop("src", ref_paths["src"], is_src=True)
            add_crop("target", ref_paths["tgt"], glint=check_data["source_to_target"][i][i], w600k=tgt_lm[i]["score"])
            for arm_id, _, _ in ARMS:
                pr = ppl_map[(case, i + 1, arm_id)]
                add_crop(
                    arm_id,
                    arm_paths[arm_id],
                    glint=pr["glint"],
                    w600k=pr["w600k"],
                    w600k_cross=pr["w600k_cross"],
                    nme=pr["nme"],
                    sharpness=pr["sharpness"],
                )

        images_db = {}
        for arm_id, _, _ in ARMS:
            ir = img_map[(case, arm_id)]
            images_db[arm_id] = {
                **ir,
                "link": rel_url(arm_paths[arm_id], root),
                "flags": anom_map.get((case, arm_id), []),
            }

        make_sheets(root, case, title, ref_paths, arm_paths, face_crop_rel, faces_db, images_db)

        sample_ir = img_map[(case, "plain-f1")]
        cases_db[case] = {
            "title": title,
            "split": split,
            "face_widths": [round(b[2] - b[0]) for b in boxes["tgt_image"]],
            "eligible_hands": sample_ir["eligible_hands"],
            "eligible_gestures": sample_ir["eligible_gestures"],
            "refs": {k: rel_url(v, root) for k, v in ref_paths.items()},
            "images": images_db,
            "faces": faces_db,
        }

    payload = {
        "case_order": [c[0] for c in CASES],
        "cases": cases_db,
        "audit": {
            "all_5": audit["all_5"],
            "val_4": audit["val_4"],
            "anomalies": audit["anomalies"],
            "rerun_drift": audit["rerun_drift"],
        },
    }
    html = PAGE.replace("DATA_HERE", json.dumps(payload, allow_nan=False, ensure_ascii=False))
    (root / "index.html").write_text(html, encoding="utf-8")
    print(f"Wrote {root / 'index.html'} and 10 inspection sheets in {root / 'sheets'}")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]))
