"""Rebuild the illustrated A/U02 walkthrough from the sealed bank and updates.jsonl."""

from pathlib import Path
import base64
import hashlib
import sys
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

import json


def j(p):
    return json.load(open(p + ".json", encoding="utf8"))


def jr(p):
    return j("judge_results/" + p)


r = jr("reward")
c = j("credit")
v = jr("response_validated")
m = jr("metrics")
w = j("judge_workspace/manifest")

bank = j("bank.commit")
assert (
    bank["sha256"] == "36a19232d89758c8c43eef15da549933a426f158aafdbd8e9b103bf97f841c85"
)
u = next(
    x
    for x in map(json.loads, open("updates.jsonl", encoding="utf8"))
    if x["bank_sha256"] == bank["sha256"]
)
assert (
    u["arm"] == "A"
    and u["effective_update"] == 2
    and u["accepted"]
    and len(u["checks"]) == 8
)
assert len(m["required_files_read"]) == 20 and set(m["required_files_read"]) == set(
    w["required_files"]
)
assert m["status"] == "ok" and not m["numeric_repairs"] and r["lambda_rank"] == 0
assert c["advantage"] == r["advantage"] and c["steps"] == 40 and c["sde_steps"] == [9]
for path, digest in bank["files"].items():
    if path.endswith((".json", ".png")) and Path(path).is_file():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, path
ids = r["ordered_anonymous_ids"]
items = {x["candidate_id"]: x for x in v["candidates"]}
ranks = jr("rankings")["dimensions"]
for name, x in items.items():
    i = ids.index(name)
    assert j("private/candidate_mapping")["mapping"][name]["true_index"] == i
    for row in x["regions"]:
        if row["evaluable"]:
            k = r["region_ids"].index(row["region_id"])
            exp = sum(int(t) * p for t, p in row["score_distribution"].items()) / 400
            assert abs(exp - r["scores"][i][k]) < 1e-6
    for k, value in enumerate(r["advantage"][i]):
        tr = u["transitions"][i]
        assert (
            tr["candidate"] == i
            and abs(value * tr["weights"][k] + tr["contributions"][k]) < 1e-6
        )
out = Path(sys.argv[1])
doc = Document()
doc.sections[0].page_width = Inches(8.5)
doc.sections[0].page_height = Inches(11)
style = doc.styles["Normal"]
style.font.name = "Times New Roman"
style.font.size = Pt(12)
style.element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
style.paragraph_format.space_after = Pt(6)
style.paragraph_format.line_spacing = 1.12
foot = doc.sections[0].footer.paragraphs[0]
foot.add_run(
    "GEMINI    /    双人动作迁移     •     A 组 U02                                      "
).font.size = Pt(9)
field = OxmlElement("w:fldSimple")
field.set(qn("w:instr"), "PAGE")
foot._p.append(field)
html = [
    """<!doctype html><html lang=zh-CN><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1"><title>Gemini 如何给一组候选打分</title>
<style>body{max-width:1000px;margin:auto;padding:3vw;font:17px/1.8 "Microsoft Yahei",sans-serif;color:#192c40}h1,h2{line-height:1.4;margin-top:2em}h2{border-top:1px solid #ccd9df;padding-top:1.2em}small{display:block;color:#47667a;margin:12px 0}figure{margin:18px 0;display:flex;gap:1%;align-items:center}img{min-width:0;flex:1;cursor:zoom-in;width:100%}table{border-collapse:collapse;width:100%;font-size:clamp(11px,1.65vw,16px)}th,td{text-align:center;padding:6px 2px;border-bottom:1px solid #dfebef}th{background:#16465a;color:white}tr:nth-child(odd){background:#f0f6f8}dialog{padding:0;max-width:96vw;max-height:94vh;overflow:auto;border:none}dialog::backdrop{background:#071f30de}dialog img{display:block;width:auto;cursor:zoom-out}@media(max-width:600px){figure{flex-wrap:wrap}img{flex-basis:48%}}@media print{h2{break-before:page}figure,table{break-inside:avoid}}</style><body>"""
]


def head(t, first=False):
    html.append(f"<h1>{t}</h1>" if first else f"<h2>{t}</h2>")
    h = doc.add_heading(t, level=0 if first else 1)
    h.paragraph_format.page_break_before = not first
    h.paragraph_format.space_before = Pt(0)
    h.runs[0].font.size = Pt(18 if first else 15)
    h.runs[0].font.color.rgb = RGBColor.from_string("101C24")


def p(t, small=False):
    tag = "small" if small else "p"
    html.append(f"<{tag}>{t}</{tag}>")
    run = doc.add_paragraph().add_run(t)
    if small:
        run.font.size = Pt(10)
        run.font.color.rgb = RGBColor.from_string("416174")


def pics(paths, caption, width=5.9):
    line = doc.add_paragraph()
    line.alignment = 1
    html.append("<figure>")
    for path in paths:
        if not path.startswith(("000", "advantage")):
            assert path in w["required_files"]
            path = "judge_workspace/" + path
        line.add_run().add_picture(path, width=Inches(width / len(paths)))
        data = base64.b64encode(Path(path).read_bytes()).decode()
        html.append(f'<img alt="{path}" src="data:image/png;base64,{data}">')
    html.append("</figure>")
    p(caption, True)


def table(rows):
    html.append("<table>")
    t = doc.add_table(rows=0, cols=len(rows[0]))
    for n, row in enumerate(rows):
        tag = "th" if not n else "td"
        html.append("<tr>" + "".join(f"<{tag}>{x}</{tag}>" for x in row) + "</tr>")
        cells = t.add_row().cells
        for cell, x in zip(cells, row):
            q = cell.paragraphs[0]
            q.alignment = 1
            q.paragraph_format.space_before = Pt(3)
            q.paragraph_format.space_after = Pt(3)
            run = q.add_run(str(x))
            run.font.size = Pt(10)
            sh = OxmlElement("w:shd")
            sh.set(
                qn("w:fill"), "16465A" if not n else ("EBF3F5" if n % 2 else "F8FAFC")
            )
            cell._tc.get_or_add_tcPr().append(sh)
            if not n:
                run.font.color.rgb = RGBColor.from_string("FFFFFF")
    html.append("</table>")


def candidate(x, kind="full"):
    return f"candidates/{x}/{kind}.png"


head("Gemini 如何给一组双人动作迁移图打分", True)
p("空间 GRPO 脸手联合基线   /   第 2 次有效更新   /   2026 年 12 月 21 日", True)
p(
    "同一组里，C05 排第一，C06 排最后。两张图中左边人物的脸都拿到 4 分，右手却相差 3 分。训练时，C06 的脸仍得到正向反馈，右手则得到负向反馈。"
)
pics(
    [candidate("C05"), candidate("C06")],
    "左为 C05，右为 C06。先看左边人物抱臂时露出的指节，再看两人的脸。",
    5.6,
)
p(
    "一次 rollout 从同一张源图、目标骨架和编辑指令出发，生成 8 张候选。Gemini 看完 20 张图片，逐人评价脸和手，再给出组内排名。训练代码按部位计算相对表现，把反馈分配到对应区域。"
)
p(
    "本例取自 Glimmer 局部复评用到的 A 组 U02。最初 20 图复评用的是另一个校准样例 1345。下文只解释 U02 的实际记录，模型评语未经人工裁定。",
    True,
)
head("01   一张源图，一幅骨架，八次采样")
pics(
    ["references/source.png", "references/target_pose.png"],
    "左图确定身份、服饰和场景。右图给出目标动作，评分工作区没有目标实拍图。",
    5.3,
)
p(
    "目标画面从左到右依次为 P1 和 P2。P1 双臂交叠，P2 一只手举到头顶，另一只手藏在 P1 身后。左右手按人物自身区分，评分时要从前臂追到手腕。"
)
p(
    "本组每张图去噪 40 步，记录的随机转移索引为 9，从 0 开始计数。系统将真实轨迹编号打乱，Gemini 仅看到 C01 至 C08。"
)
table(
    [
        ["提示要求的批次", "图片内容", "数量"],
        ["第一批", "源图、骨架、脸板、手板", 4],
        ["第二批", "C01–04 整图和细节图", 8],
        ["第三批", "C05–08 整图和细节图", 8],
    ]
)
p(
    "Gemini Helium High 一次通过校验，工具读取 20/20 张，整次延迟 306.7 秒。三批是一次组评里的读图安排，耗时只代表本组。",
    True,
)
head("02   先看整图，检查人物和动作")
for start in (1, 5):
    pics(
        [candidate(f"C{i:02}") for i in range(start, start + 4)],
        "从左至右    "
        + "      /      ".join(f"C{i:02}" for i in range(start, start + 4)),
    )
p(
    "八张图里两人的相对位置很稳定。Gemini 记录了一个整图差异，源图中 P2 的珍珠手链只在 C05、C06、C07 中保留。手链可以影响整体判断，不能据此认定指骨有问题。"
)
p(
    "整体还要核对人数、姿态、衣着、身份、背景和全身结构。随后逐个区域写下可见证据、可评估性、置信度、错误类型和修正建议。"
)
head("03   横向对照两张脸和四只手")
pics(
    ["face_roi_board.png"],
    "人脸对照板。每行从源脸开始，向右依次为 C01 至 C08。上行为 P1，下行为 P2。",
)
p(
    "身份看眼距、鼻形和下颌，结构看五官位置与轮廓，细节看纹理和清晰度。Gemini 认为 C04 的 P1 仍像本人，但高光偏平、睫毛和唇缘偏软，因此脸部给 3 分。"
)
pics(
    ["hand_roi_board.png"],
    "手部对照板。从上到下为 P1 左手、P1 右手、P2 左手、P2 右手。最后一行有裁剪框，仍可能看不见手。",
)
p(
    "手部检查掌指连接、手腕衔接、指节形态和纹理。手势与目标不符单独记录。P2 右手被正常遮挡，8 张都留空。两人是否接触也缺少证据，交互项同样留空。"
)
head("04   同样是抱臂，为什么右手相差 3 分？")
pics(
    [candidate(x, "detail") for x in ["C05", "C06"]],
    "左为 C05，右为 C06。看细节图中 P1 交叉的前臂，结合整图确认手的归属。",
)
table(
    [
        ["P1 右手", "掌指连接", "手腕", "形态", "纹理", "区域分"],
        ["C05"]
        + [
            items["C05"]["regions"][1]["attributes"][k]["score"]
            for k in ("topology", "wrist", "shape", "texture")
        ]
        + [4],
        ["C06", 1, 3, 1, 2, 1],
    ]
)
p(
    "C05 可以看清卷握的四指，腕部过渡顺畅。C06 的腕部仍连续，但 Gemini 认为指缝消失，几根手指连成一块，标记为 fused_fingers。"
)
p(
    "评分从 4 到 0 依次表示自然、轻微偏差、明显缺陷、严重损坏、确认缺失或完全错误。手指粘连只允许给 0 或 1 分，即使腕部得 3 分，也不能把区域分平均到 2 分。"
)
p(
    "正常遮挡时保留空值，排序时排除。异常缺失需要可见证据，检测器漏框本身不够。若错误标签、分数或概率分布违反规则，原答无法直接通过校验。",
    True,
)
head("05   八张候选怎么排，哪些分数能用？")
rows = [["总排名", "候选", "整体", "P1 脸", "P1 左手", "P1 右手", "P2 脸", "P2 左手"]]
for n, (name,) in enumerate(ranks["overall"]["rank_groups"], 1):
    x = items[name]
    rows.append(
        [n, name, x["overall_score"]]
        + [x["regions"][i]["score"] for i in [2, 0, 1, 5, 3]]
    )
table(rows)
p(
    "表内是整数档。每张图另有 P2 右手和交互两个空值。8 张图共 56 项局部判断，其中 40 项有分，16 项不参与相应维度的排序。",
    True,
)
p(
    "Gemini 先给每张图独立评分，再分别排整体、两张脸、四只手和交互。每个维度都要交代 8 个编号的去向，允许并列。"
)
p(
    "只看 P1 右手，顺序为 C05 ＞ C02 ＝ C08 ＞ C03 ＞ C01 ＞ C04 ＞ C07 ＞ C06。C02 的整体名次只有第六，右手却并列第二。"
)
p(
    "每个可评区域还给出 0 至 4 档的主观概率，合计 100%。整数分取概率最大的档位之一。程序用各档分数乘对应概率后求和，再除以 4，得到 0 到 1 的区域分。"
)
p(
    "C06 的 P1 右手有 15% 落在 0 分，85% 落在 1 分，其余为零。期望分为 0.85，归一化后为 0.2125。该值触发低分保护，不能给这只手正向反馈。"
)
p(
    "本组排名权重为 0。整体排名和局部排名都保留作分析，区域期望分用于检查低分，具体训练信号还要看各项属性。"
)
head("06   从右手的五项指标算出训练信号")
p(
    "每个属性只与同一个人的同一个部位比较。先把 Gemini 属性分除以 4，再算它在 8 张图里偏离均值多少个标准差，得到 z 值。手势另取关键点与目标的匹配分。"
)
rows = [["C06 右手", "输入值", "组均值", "标准差", "权重", "加权后"]]
total = 0
for label, (key, d) in zip(
    ["掌指连接", "手腕", "形态", "纹理", "手势"],
    c["region_statistics"]["face_hand"]["p1:right_hand"]["per_channel"].items(),
):
    x = c["candidates"][7]["face_hand_scores"]["p1:right_hand"][key]
    part = (x - d["mean"]) / d["std"] * d["weight"]
    total += part
    rows.append(
        [
            label,
            f"{x:.4f}",
            f"{d['mean']:.4f}",
            f"{d['std']:.4f}",
            f"{d['weight']:.0%}",
            f"{part:+.4f}",
        ]
    )
assert abs(total - r["advantage"][7][1]) < 1e-6
table(rows)
p(
    "加权后相加得到 −0.9981。手势接近目标，但掌指连接和形态明显落后。低分保护只截掉正值，因此保留这次负值。表内数字经四舍五入。"
)
p(
    "每项至少要有 4 个有效样本，标准差须大于 0.05。人脸余弦相似度映射到 0 至 1 后，门限为 0.025。未过门限的属性不贡献优势。"
)
p(
    "脸部分配给身份、结构、细节和人脸余弦相似度的权重分别为 40%、25%、15% 和 20%。P1 的身份和结构全组满分，余弦相似度标准差仅 0.020，只有细节拉开差距。"
)
p(
    "因此 C06 的 P1 脸部优势为 +0.1500，右手为 −0.9981。即便一张图排名垫底，训练也能保留其中表现好的局部。"
)
head("07   把分数送回正确的轨迹和区域")
pics(
    ["0007/masks.png"],
    "C06 对应训练轨迹 0007。左侧是候选及定位框，中间叠加区域掩码，右侧显示各区域覆盖范围。",
)
pics(
    ["advantage.png"],
    "八条轨迹的空间优势示意。按原始轨迹 0000 至 0007 排列，对应 C07、C04、C08、C05、C03、C02、C01、C06。",
    3.85,
)
p(
    "本次两张脸各占 25%。手部按人平分另 50%，P1 两手各占 12.5%，P2 仅左手可评，占 25%。C06 的 P1 右手在本次回放中的损失贡献为 −0.125 × (−0.9981) ≈ +0.1248。"
)
p(
    "训练在索引 9 回放 8 条轨迹，全部通过 KL 检查，日志记录 accepted=true。更新获准仅表示通过本次检查，不能据此推断留出集效果改善。",
    True,
)
for start in (1, 3, 7):
    pair = [f"C{start:02}", f"C{start + 1:02}"]
    head("附图   " + " 和 ".join(pair) + " 的局部证据")
    pics(
        [candidate(x, "detail") for x in pair],
        f"左为 {pair[0]}，右为 {pair[1]}。C05 和 C06 的细节图见第 04 节。",
    )
    for x in pair:
        p(x + "   " + items[x]["overall_evidence"])
    if start == 7:
        p(
            "核对记录   /   phase1-run-20261221T0825Z，A 组 U02，author4_pair_180_67f26705。协议 group-face-hand-v1。",
            True,
        )
        p(
            "输入和规则见 judge_workspace 的 manifest.json、judge_prompt.md 与 rubric.md。原评、排序和分数见 judge_results 的 response_validated.json、rankings.json 和 reward.json。credit.json 记录分项优势，updates.jsonl 通过 bank SHA256 关联实际更新。",
            True,
        )
html.append(
    """<dialog title="点击关闭"><img alt="原尺寸查看"></dialog><script>const d=document.querySelector("dialog");document.querySelectorAll("figure img").forEach(i=>{i.tabIndex=0;i.onclick=()=>{d.firstChild.src=i.src;d.showModal();d.scrollTo(0,0)};i.onkeydown=e=>{if(e.key==="Enter")i.click()}});d.onclick=()=>d.close()</script></body></html>"""
)
with out.with_suffix(".html").open("x", encoding="utf8") as fp:
    fp.write("".join(html))
with out.with_suffix(".docx").open("xb") as fp:
    doc.save(fp)
out.with_suffix(".md").open("x", encoding="utf8").write(
    "\n\n".join(p.text for p in doc.paragraphs if p.text)
)
