#!/usr/bin/env python3
"""Author the four-page U100 rollout report from the verified review evidence."""
import argparse
import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


INK = "172C38"
MUTED = "4D626F"
RENDERED_WIDTH = 6.5


def shade(cell, fill):
    item = OxmlElement("w:shd")
    item.set(qn("w:fill"), fill)
    cell._tc.get_or_add_tcPr().append(item)


def typography(style, size, *, bold=False, color=INK):
    style.font.name = "Times New Roman"
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.color.rgb = RGBColor.from_string(color)
    attrs = style.element.get_or_add_rPr().rFonts
    attrs.set(qn("w:eastAsia"), "Microsoft YaHei")


def set_up(doc):
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Inches(8.5), Inches(11)
    sec.left_margin = sec.right_margin = Inches(1)
    sec.top_margin = sec.bottom_margin = Inches(1)
    sec.footer_distance = Inches(.58)
    normal = doc.styles["Normal"]
    typography(normal, 11.5)
    normal.paragraph_format.line_spacing = 1.1
    normal.paragraph_format.space_after = Pt(7)
    for key, size in [("Title", 20), ("Heading 1", 15), ("Heading 2", 12.5)]:
        style = doc.styles[key]
        typography(style, size, bold=True)
        style.paragraph_format.space_before = Pt(9 if key != "Title" else 0)
        style.paragraph_format.space_after = Pt(5)
        style.paragraph_format.keep_with_next = True
        for border in style.element.xpath("./w:pPr/w:pBdr/w:bottom"):
            border.set(qn("w:val"), "nil")
    for key, size in [("Caption", 9.2), ("Subtitle", 10.5), ("Footer", 9)]:
        style = doc.styles[key]
        typography(style, size, color=MUTED)
        style.paragraph_format.space_before = Pt(0)
        style.paragraph_format.space_after = Pt(5)
    footer = sec.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer.add_run("双人 V9.1.1 RL 单组复盘   ")
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    footer._p.append(field)
    doc.core_properties.title = "双人强化学习 U100 单组复盘"
    doc.core_properties.subject = "小红书双人 V9.1.1 训练进度与单组 Guarded-GDPO 奖励分析"


def table(doc, header, rows, widths, *, highlight=()):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.autofit = False
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for col, width in zip(t.columns, widths):
        col.width = Inches(width)
    for idx, values in enumerate([header, *rows]):
        row = t.rows[0] if idx == 0 else t.add_row()
        prop = row._tr.get_or_add_trPr()
        prop.append(OxmlElement("w:cantSplit"))
        if not idx:
            prop.append(OxmlElement("w:tblHeader"))
        for j, (cell, value, width) in enumerate(zip(row.cells, values, widths)):
            cell.width = Inches(width)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            if not idx:
                shade(cell, "E3EDF2")
            elif idx in highlight:
                shade(cell, "FFF2DF")
            elif idx % 2 == 0:
                shade(cell, "F5F8FA")
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if not j or len(str(value)) > 10 else WD_ALIGN_PARAGRAPH.RIGHT
            p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(2.4)
            p.paragraph_format.line_spacing = 1
            run = p.add_run(str(value))
            run.font.size = Pt(9.3)
            run.bold = idx == 0 or idx in highlight
    return t


def fig(doc, path, caption):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    shape = p.add_run().add_picture(str(path), width=Inches(RENDERED_WIDTH))
    shape._inline.docPr.set("descr", caption)
    doc.add_paragraph(caption, style="Caption")


def source(doc, line):
    doc.add_paragraph(line, style="Caption")


def display(value):
    return "—" if value is None else f"{value:.3f}"


def summary(doc, data):
    doc.add_paragraph("双人强化学习 U100 单组复盘", style="Title")
    doc.add_paragraph("小红书双人 V9.1.1    2026-12-08 至 12-11，美东时间", style="Subtitle")
    doc.add_heading("摘要", 1)
    doc.add_paragraph("原 RL 从单人 U7000 FaceID 移植权重直接起跑。有效训练链保留 130／600 步，累计 2,080 张候选。第 3 段一度写到 U133，随后从 U130 恢复。第 4 段只记录到加载 Policy，截至 12 月 11 日 04:03 已无训练进程。〔1〕")
    doc.add_paragraph("固定 25 对的独立综合分以初始化 0.74995 为最高。U100 是最接近初始化的 RL 点，得分 0.74966。选取 U100 第 0 组复盘，是因为候选 #0 的右手有明显畸形，而完整 30/30 配方将它从负优势排到正优势。〔2、3〕")

    doc.add_heading("训练与恢复", 1)
    rows = []
    ranges = [("U001–065", "U066–068", "第 1 段停在 U068，日志无异常栈"),
              ("U066–115", "U116–119", "SpatialReward 响应缺少 JSON"),
              ("U116–130", "U131–133", "SpatialReward 再次解析失败"),
              ("—", "—", "从 U130 恢复，日志停在加载 Policy")]
    for phase, row in zip(data["phases"], ranges):
        rows.append([phase["segment"][-3:], phase["launch_est"], *row])
    table(doc, ["段", "启动（美东）", "保留更新", "回滚更新", "退出时的证据"], rows,
          [.39, .93, 1.06, 1.06, 3.06])
    source(doc, "双人 FaceID SFT 的 U200 平均身份从 0.588 降到 0.524，退出时未保存 U200。直接 RL 使用移植起点，SHA 见 [1]。")
    source(doc, f"前三段有效更新的单步中位耗时分别为 {data['timing_minutes'][0]:.1f}、{data['timing_minutes'][1]:.1f}、{data['timing_minutes'][2]:.1f} 分钟，含出图、打分和 replay。")

    doc.add_heading("固定 25 对 ODE 验证", 1)
    vals = []
    for row in data["ode"]:
        n = row["regressed"]
        gate = "基线" if n is None else ("人数未过" if n else "通过")
        vals.append([row["label"], f"{row['score']:.5f}", *[display(row[k]) for k in
                     ("pose", "hands", "identity", "binding", "background")], gate])
    table(doc, ["权重", "综合分", "姿态", "手部", "身份", "绑定", "背景", "门禁"], vals,
          [.67, .82, .73, .73, .73, .73, .73, 1.36], highlight=(5,))
    source(doc, "U25、U75 都是同一对触发人数门禁。U125 已过门禁，综合分 0.74810。独立 test 25 对尚无结果。〔2〕")


def contact_sheet(doc, root, case):
    doc.add_page_break()
    doc.add_heading("固定条件下的 8 张候选", 1)
    doc.add_paragraph(f"{case['pair_id']}。第 0 组共 8 张，与第 1 组一起完成 U100 更新。生成走 10 步 rollout，随机转移位于 SDE index {case['sde_step']}。〔3〕")
    fig(doc, root / "case" / "conditions.jpg", "图 1    Source A 为同源双人外观参考。其余三张是固定的目标姿态条件。")
    fig(doc, root / "case" / "candidates.jpg", "图 2    标注的是原训练 advantage。候选 #0 的右手在红框内，候选 #4 的原始 advantage 最高。")


def hand_audit(doc, root, case):
    doc.add_page_break()
    doc.add_heading("手部定位分与解剖质量给出不同排序", 1)
    fig(doc, root / "case" / "right-hands.jpg", "图 3    取人物 0 的右手。候选 #0 指部重叠并有半透明重影。标注的局部分来自实际 SpatialReward 输出。")
    rows = []
    for i, (c, a) in enumerate(zip(case["group"]["candidates"], case["original"])):
        rw = c["reward"]
        region = c["spatial"]["regions"]["0:right_hand"]
        state = {"severe": "严重", "obvious": "明显"}.get(region.get("pq", {}).get("severity"), "不可评估")
        rows.append([f"#{i}", f"{a:+.3f}", *[display(rw[k]) for k in
                     ("identity", "hands", "spatial_face", "spatial_hand")], state])
    table(doc, ["候选", "原优势", "Glint ID", "Hands42", "脸 VLM", "手 VLM", "右手判定"],
          rows, [.67, .9, .92, .92, .92, .92, 1.25], highlight=(1, 5))
    face_four = case["group"]["candidates"][4]["reward"]["spatial_face"]
    doc.add_paragraph(f"候选 #4 原优势最高（+1.183），脸 VLM {face_four:.3f}、Hands42 0.785，右手不可评估。#2 的手 VLM 0.552 为全组最高，原优势 −0.327。〔3〕")
    doc.add_paragraph("候选 #0 的右手局部分封顶至 0.120。聚合其他手部区域后，整张手部 VLM 为 0.232。")


def reweight(doc, data):
    doc.add_page_break()
    doc.add_heading("候选 #0 为什么在 30/30 下翻正", 1)
    doc.add_paragraph("新配方给脸、手 VLM 各 30%，Glint ID 15%，Hands42 10%，绑定 10%，布局 5%。")
    case = data["case"]
    rows = [[f"#{i}", *[f"{case[key][i]:+.3f}" for key in ("original", "only_hand", "new", "guarded")]]
            for i in range(8)]
    table(doc, ["候选", "原配方", "仅相对加倍手 VLM", "脸手 VLM 各 30%", "再加坏手规则"],
          rows, [.65, 1.08, 1.68, 1.6, 1.49], highlight=(1,))
    doc.add_paragraph("手部加权本身将 #0 从 −0.648 压到 −0.831。完整 30/30 提高脸 VLM，并退出姿态、背景训练奖励，才把它抬到 +0.405。原配方下，姿态与背景对该候选的加权组内贡献合计约 −0.359。脸 VLM 在新配方中的贡献从 +0.093 升到 +0.278。〔3〕")
    doc.add_paragraph("定位可靠时，若有手部区域被判严重，就将整项手部 VLM 分置零。离线规则要求候选手框不超过画布面积 15%，面积不超过对应目标手框的 2 倍，且与目标框 IoU 至少 0.30。#0 应用后回到 −0.199。固定 2,080 张候选中，18 张被标为严重坏手，正优势数为原配方 5 张、完整 30/30 下 8 张、加规则后 2 张。重新排序共更换了 112／260 个组的首选候选。〔3〕")
    doc.add_paragraph("这组回放固定所有候选和评分，展示的是更新方向如何改变。新配方的出图收益仍需从同一父 SHA 跑等预算对照，用相同 seed 评估脸手，同时保留姿态与 Source A 背景门禁。")
    doc.add_heading("核查位置", 2)
    source(doc, "[1] 服务器实验 rl-direct-v1 下的 pipeline-state.json、logs/segment-*.log 和 U130 commit。")
    source(doc, "[2] 各训练段 output/segment-*/ode-*.json，验证行按 pair_id、seed 与 condition SHA 对齐。")
    source(doc, "[3] output/segment-002/rollout-000100/rollout.json、replay.json，以及本报告同目录的 evidence.json。")
    source(doc, f"移植起点 SHA256 {data['initialization']['sha256']}")
    source(doc, f"U130 SHA256 {data['checkpoint']['sha256']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    root = args.folder.resolve()
    with (root / "evidence.json").open(encoding="utf8") as stream:
        data = json.load(stream)
    assert data["effective_updates"] == 130 and data["case"]["pair_id"] == "pair_050_6ac78549"
    assert len(data["case"]["group"]["candidates"]) == 8
    doc = Document()
    set_up(doc)
    summary(doc, data)
    contact_sheet(doc, root, data["case"])
    hand_audit(doc, root, data["case"])
    reweight(doc, data)
    with args.output.open("xb") as stream:
        doc.save(stream)


if __name__ == "__main__":
    main()
