"""Build unenhanced 112x112 face ROI comparison HTMLs + randomized blind-review HTML for P0.

Generates inside <out_dir>:
  - p0_01_身份替换对照.html
  - p0_02_强度与时段对照.html
  - p0_03_层级消融对照.html
  - p0_盲测随机对照.html + p0_盲测答案.csv + p0_盲测打分表.csv
"""

import argparse
import csv
from html import escape
import json
from pathlib import Path
import random
from urllib.parse import quote

from p0_manifest import VAL16_SPECS

CSS = """
*{box-sizing:border-box}
body{margin:0 auto;padding:20px;background:#f5f4f0;color:#1d2825;max-width:1760px;font:14px/1.5 system-ui,"Microsoft YaHei",sans-serif}
h1{font-size:24px;margin:0 0 6px}
h2{font-size:17px;margin:18px 0 8px;border-bottom:1px solid #d4d8d2;padding-bottom:4px}
p.desc{color:#4d5753;margin:4px 0 12px}
.toolbar{position:sticky;top:0;z-index:10;background:#f5f4f0;padding:8px 0 10px;border-bottom:1px solid #d4d8d2;display:flex;gap:10px;flex-wrap:wrap;align-items:center}
input,select{font:inherit;padding:4px 8px;border:1px solid #c2cac6;border-radius:4px;background:#fff}
.card{background:#fff;border:1px solid #dce0da;border-radius:8px;padding:12px;margin:12px 0}
.card-head{display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:8px;font-size:13px;color:#4a5551}
.tags{display:inline-flex;gap:5px;flex-wrap:wrap}
.tag{background:#e8f1ee;color:#185a4a;padding:1px 7px;border-radius:10px;font-size:12px}
.row{display:flex;gap:8px;overflow-x:auto;padding-bottom:4px}
figure{margin:0;flex:0 0 126px;text-align:center;background:#fafaf8;border:1px solid #e6e9e4;border-radius:6px;padding:5px}
figure img{width:112px;height:112px;display:block;margin:0 auto 4px;image-rendering:auto;border-radius:3px}
figcaption{font-size:11.5px;line-height:1.35;color:#2c3633}
.meta{font-size:11px;color:#5c6662;margin-top:2px;font-family:ui-monospace,Consolas,monospace}
.miss{width:112px;height:112px;display:flex;align-items:center;justify-content:center;background:#eee;color:#933;font-size:12px;margin:0 auto 4px}
a{color:#156250;text-decoration:none}
a:hover{text-decoration:underline}
[hidden]{display:none}
"""


def fmt(v, nd=3):
    return "—" if v is None else f"{v:.{nd}f}"


def img_fig(root: Path, title: str, face_rel: str, full_rel: str, meta_lines: list):
    face_path = root / face_rel
    if face_path.is_file():
        img_html = (
            f'<a href="{quote(full_rel)}" target="_blank">'
            f'<img loading="lazy" src="{quote(face_rel)}" alt="{escape(title)}"></a>'
        )
    else:
        img_html = '<div class="miss">未检出脸</div>'
    meta_html = "".join(f'<div class="meta">{escape(m)}</div>' for m in meta_lines)
    return f"<figure>{img_html}<figcaption><b>{escape(title)}</b>{meta_html}</figcaption></figure>"


def build_group_page(
    root: Path,
    fixed: dict,
    summary: dict,
    title: str,
    subtitle: str,
    arm_cols: list,  # list of (arm_id, short_title)
    out_name: str,
    include_donor_src: bool = False,
):
    cards = []
    for spec in VAL16_SPECS:
        pid = spec["pair_id"]
        did = spec["donor_id"]
        finfo = fixed[pid]
        tags_html = "".join(f'<span class="tag">{escape(t)}</span>' for t in spec["tags"])
        figs = []
        # Source face
        s_lap = finfo["source_sharpness"]["laplacian_var"]
        figs.append(
            img_fig(
                root,
                "Source 源脸",
                f"{pid}-source.png",
                f"{pid}-source.png",
                [f"sup={finfo['support']}", f"lap={s_lap:.0f}"],
            )
        )
        # Target GT face
        gt_lap = finfo["gt_sharpness"]["laplacian_var"] if finfo.get("gt_sharpness") else None
        figs.append(
            img_fig(
                root,
                "Target GT 脸",
                f"{pid}-gt-face.png",
                f"{pid}-target.png",
                ["目标姿态GT", f"lap={fmt(gt_lap, 0)}"],
            )
        )
        # Donor face (for 0.1)
        if include_donor_src:
            figs.append(
                img_fig(
                    root,
                    "Donor 替换源脸",
                    f"{did}-source.png",
                    f"{did}-source.png",
                    [did[:14]],
                )
            )
        # Arm columns
        for arm_id, short_title in arm_cols:
            if arm_id not in summary["arms"]:
                continue
            rows_by_p = {r["pair"]: r for r in summary["arms"][arm_id]["rows"]}
            r = rows_by_p[pid]
            lap = r["sharpness"]["laplacian_var"] if r.get("sharpness") else None
            meta = [
                f"w={fmt(r['w600k'])} g={fmt(r['glint'])}",
                f"nme={fmt(r['nme'], 4)} lap={fmt(lap, 0)}",
            ]
            if include_donor_src:
                meta.append(f"donW={fmt(r['w600k_donor'])}")
            else:
                meta.append(f"wr={r['telemetry']['actual_write_calls']}")
            figs.append(
                img_fig(
                    root,
                    short_title,
                    f"{arm_id}/{pid}-face.png",
                    f"{arm_id}/{pid}.png",
                    meta,
                )
            )
        card = (
            f'<div class="card" data-case="{escape(pid)}" data-tags="{escape(" ".join(spec["tags"]))}">'
            f'<div class="card-head"><div><b>{escape(pid)}</b> · note={escape(finfo["note"])} · support={finfo["support"]} '
            f'<span class="tags">{tags_html}</span></div>'
            f'<div><a href="{quote(pid + "-target.png")}" target="_blank">Target整图 ↗</a></div></div>'
            f'<div class="row">{"".join(figs)}</div></div>'
        )
        cards.append(card)

    html = f"""<!doctype html>
<html lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>{escape(title)}</title><style>{CSS}</style></head><body>
<h1>{escape(title)}</h1>
<p class="desc">{escape(subtitle)}（全部为未经超分/锐化的原始 112×112 对齐脸 ROI；点击人脸图查看对应整图。）</p>
<div class="toolbar">
  <input id="q" placeholder="筛选样本号或标签（如 侧脸 / 帽檐 / 手部 / 小脸）" size="38">
  <output id="cnt"></output>
</div>
<main>{"".join(cards)}</main>
<script>
function upd(){{
  const q=document.getElementById('q').value.trim().toLowerCase();
  let n=0;
  for(const c of document.querySelectorAll('.card')){{
    const hay=(c.dataset.case+' '+c.dataset.tags).toLowerCase();
    c.hidden=!!(q && !hay.includes(q));
    if(!c.hidden) n++;
  }}
  document.getElementById('cnt').textContent='显示 '+n+' / {len(VAL16_SPECS)} 对';
}}
document.getElementById('q').addEventListener('input',upd);upd();
</script></body></html>"""
    (root / out_name).write_text(html, encoding="utf8")


def build_blind_page(root: Path, fixed: dict, summary: dict):
    """Randomized blind-review HTML comparing key arms without labels."""
    blind_arms = [
        "01A_关闭Adapter",
        "01B_正确全局与局部",
        "01E_他人全局与局部",
        "02D_强度0.50全程",
        "02F_强度0.50前20步",
        "02G_强度0.50后20步",
        "03A_浅层3_7",
        "03C_深层27_31",
    ]
    avail = [a for a in blind_arms if a in summary["arms"]]
    rng = random.Random(20261221)
    cards = []
    key_rows = []
    sheet_rows = []

    for spec in VAL16_SPECS:
        pid = spec["pair_id"]
        finfo = fixed[pid]
        order = list(avail)
        rng.shuffle(order)
        figs = [
            img_fig(root, "Source 源脸", f"{pid}-source.png", f"{pid}-source.png", ["参考身份"]),
            img_fig(root, "Target GT 脸", f"{pid}-gt-face.png", f"{pid}-target.png", ["参考目标姿态"]),
        ]
        for idx, arm_id in enumerate(order):
            lbl = chr(65 + idx)
            figs.append(img_fig(root, f"候选 {lbl}", f"{arm_id}/{pid}-face.png", f"{arm_id}/{pid}.png", ["点击看整图"]))
            key_rows.append([pid, lbl, arm_id, summary["arms"][arm_id]["label"]])
            sheet_rows.append([pid, lbl, "", "", "", "", "", ""])
        cards.append(
            f'<div class="card"><div class="card-head"><b>{escape(pid)}</b>'
            f'<a href="{quote(pid + "-target.png")}" target="_blank">Target整图 ↗</a></div>'
            f'<div class="row">{"".join(figs)}</div></div>'
        )

    with (root / "p0_盲测答案.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["样本", "盲测列", "arm_id", "配置说明"])
        w.writerows(key_rows)
    with (root / "p0_盲测打分表.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["样本", "盲测列", "眼形眼神", "鼻唇脸形", "清晰度", "姿态朝向", "表情自然", "总评"])
        w.writerows(sheet_rows)

    html = f"""<!doctype html>
<html lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>P0 随机打乱盲测人脸对照</title><style>{CSS}</style></head><body>
<h1>P0 随机打乱盲测人脸对照（val_16）</h1>
<p class="desc">每行候选 A~{chr(64+len(avail))} 均已按固定随机种子打乱，隐藏配置名称。包含：原生关闭、V2全开、他人替换、强度0.50全程、前20步、后20步、浅层[3,7]、深层[27,31]。答案见同目录 p0_盲测答案.csv。</p>
<main>{"".join(cards)}</main></body></html>"""
    (root / "p0_盲测随机对照.html").write_text(html, encoding="utf8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    root = args.out_dir
    fixed = json.loads((root / "fixed.json").read_text(encoding="utf8"))
    summary = json.loads((root / "p0_summary.json").read_text(encoding="utf8"))

    build_group_page(
        root,
        fixed,
        summary,
        "P0 任务 0.1 · 身份替换与特征消融对照",
        "固定源图、目标姿态、Prompt、Mask、seed=42 与 40 步 ODE，仅改变 V2 Adapter 的全局/局部 ArcFace 输入。",
        [
            ("01A_关闭Adapter", "A: 原生 OFF"),
            ("01B_正确全局与局部", "B: V2 正确全开"),
            ("01C_正确全局_局部置零", "C: 正确全局+零局部"),
            ("01D_全局置零_正确局部", "D: 零全局+正确局部"),
            ("01E_他人全局与局部", "E: 他人全替换"),
            ("01F_正确全局_他人局部", "F: 正确全局+他人局部"),
            ("01G_他人全局_正确局部", "G: 他人全局+正确局部"),
            ("01H_正确全局_局部打乱", "H: 正确全局+局部打乱"),
        ],
        "p0_01_身份替换对照.html",
        include_donor_src=True,
    )
    build_group_page(
        root,
        fixed,
        summary,
        "P0 任务 0.2 · 强度与时段消融对照（含累计幅度匹配）",
        "40 步 ODE 下对比全程强度扫频（0 / 0.15 / 0.25 / 0.30 / 0.50 / 1.00）以及前/中/后 20 步在累计量 10.0 与 20.0 下的时间位置差异。",
        [
            ("01A_关闭Adapter", "A: 0.00 OFF"),
            ("02B_强度0.15全程", "B: 0.15 全程"),
            ("02M_强度0.25全程匹配", "匹配10: 0.25全程"),
            ("02C_强度0.30全程", "C: 0.30 全程"),
            ("02D_强度0.50全程", "D: 0.50 全程"),
            ("01B_正确全局与局部", "E: 1.00 全程"),
            ("02F_强度0.50前20步", "F: 0.50 前20步"),
            ("02H_强度0.50中20步", "H: 0.50 中20步"),
            ("02G_强度0.50后20步", "G: 0.50 后20步"),
            ("02F匹配_强度1.00前20步", "F匹配: 1.00前20步"),
            ("02H匹配_强度1.00中20步", "H匹配: 1.00中20步"),
            ("02G匹配_强度1.00后20步", "G匹配: 1.00后20步"),
        ],
        "p0_02_强度与时段对照.html",
    )
    build_group_page(
        root,
        fixed,
        summary,
        "P0 任务 0.3 · 层级消融对照",
        "比较浅层 [3,7]、中层 [11,15,19,23]、深层 [27,31]、浅深联合 [3,7,27,31] 与全层在身份、五官细节、轮廓、朝向、清晰度与背景保持上的差异。",
        [
            ("01A_关闭Adapter", "原生 OFF"),
            ("03A_浅层3_7", "浅层 [3,7]"),
            ("03B_中层11_15_19_23", "中层 [11..23]"),
            ("03C_深层27_31", "深层 [27,31]"),
            ("03D_浅深联合3_7_27_31", "浅+深 [3,7,27,31]"),
            ("01B_正确全局与局部", "全层 8层"),
        ],
        "p0_03_层级消融对照.html",
    )
    build_blind_page(root, fixed, summary)
    print("Built all P0 HTML comparison pages in", root, flush=True)


if __name__ == "__main__":
    main()
