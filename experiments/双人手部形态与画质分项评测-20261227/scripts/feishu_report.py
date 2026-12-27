"""Build the Feishu review from the frozen local release. No network or model calls."""

from pathlib import Path
import csv
from html import escape
from hashlib import sha256
import json
import sys
from xml.etree import ElementTree
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
OUT = REPORT / sys.argv[1]
assert OUT.parent == REPORT and not OUT.exists()


def load(p):
    return json.loads((ROOT / p).read_bytes())


locks = load("output/release_sha256.json")
for p in (
    "output/hand_scores.csv",
    "data/review.json",
    "output/evaluation_summary.json",
    "data/protocol.json",
):
    assert sha256((ROOT / p).read_bytes()).hexdigest() == locks[p]
review = load("data/review.json")
rows = {r["id"]: r for r in load("output/all_joined.json")}
csvrows = list(
    csv.DictReader((ROOT / "output/hand_scores.csv").open(encoding="utf-8-sig"))
)
lookup = {(r["task_candidate"], r["slot"]): r for r in csvrows}
assert len(rows) == 80 and len(lookup) == 320
for key, r in rows.items():
    assert sha256((REPORT / r["pic"]).read_bytes()).hexdigest() == review[key]["sha"]
    assert all(r[k] == review[key][k] for k in ["refs", "pic", "wh", "id"])
    for i, h in enumerate(r["hands"]):
        assert all(h[k] == v for k, v in review[key]["hands"][i].items())
        a = lookup[key, h["slot"]]
        assert h["label"] == a["label"] and h["quality"] == float(a["quality"])
        for model in ["spaceA", "spaceB", "spaceC", "vbB", "vbC"]:
            score = h["scores"][model]
            col = model + ("_conf" if model.startswith("space") else "_anomaly")
            assert (score is None and not a[col]) or score[1] == float(a[col])
            if model.startswith("space") and score:
                assert score[0] == int(a[model + "_cls"])
for k, v in rows.items():
    assert [h["slot"] for h in v["hands"]] == [
        "p1:left_hand",
        "p1:right_hand",
        "p2:left_hand",
        "p2:right_hand",
    ]
OUT.mkdir()
labels = dict(
    fused_fingers="明显融合",
    narrow_adhesion="窄缝粘连",
    natural_separated="自然分开",
    normal_closed_fingers="正常并指",
    unassessable_occluded="不可判",
)
slots = ["P1 左手", "P1 右手", "P2 左手", "P2 右手"]


def gem(h):
    if "gem" not in h:
        return "无记录"
    return {True: "报融合", False: "未报融合", None: "弃答"}[
        h["gem"]["diagnosis"]["fused_or_merged"]
    ]


def hc(h, view, short=False):
    s = h["scores"]["space" + view]
    if not s or s[1] <= 0.25:
        return "无框" if short or not s else f"无框 · 低分 {s[1]:.3f}"
    return ("异常" if s[0] else "正常") + f" {s[1]:.3f}"


def tone(s):
    return (
        "red"
        if s.startswith(("异常", "报融合", "明显", "窄缝"))
        else "muted"
        if s.startswith(("无", "不可", "弃答"))
        else "green"
    )


def pic(src, w, height, region=None, boxes=()):
    if not src:
        return '<div class="missing">历史清单缺 GT</div>'
    url = (REPORT / src).as_uri()
    if not region:
        return f'<img src="{url}" width="{w}" height="{height}">'
    global idx
    idx += 1
    x, y, x2, y2 = region
    out = f'<svg width="{w}" height="{height}" viewBox="{x} {y} {x2 - x} {y2 - y}"><defs><clipPath id="clip{idx}_{w}_{x}_{y}_{x2}_{y2}"><rect x="{x}" y="{y}" width="{x2 - x}" height="{y2 - y}"/></clipPath></defs>'
    out += f'<g clip-path="url(#clip{idx}_{w}_{x}_{y}_{x2}_{y2})"><image href="{url}" width="100%" height="100%" preserveAspectRatio="none" style="width:{sizes[src][0]}px;height:{sizes[src][1]}px"/>'
    for (left, t, r, b), color in boxes:
        for stroke, sw in [("#fff", 6), (color, 4)]:
            out += f'<rect x="{left}" y="{t}" width="{r - left}" height="{b - t}" fill="none" stroke="{stroke}" stroke-width="{sw}" vector-effect="non-scaling-stroke"/>'
    return out + "</g></svg>"


sizes = {r["pic"]: r["wh"] for r in rows.values()}


def frame(r):
    return [0, 0, *r["wh"]]


def detections(r, h, v):
    key = "space" + v
    s = h["scores"][key]
    if not s or s[1] <= 0.25:
        return []
    d = next(
        d
        for d in (r if v == "A" else h)["dets"][key]
        if d["owner"] == h["slot"]
        and d["state"] == "target"
        and d["p"] == s[1]
        and d["c"] == s[0]
    )
    return [(d["xy"], "#dd3540" if s[0] else "#008b72")]


def wrap(title, content, footer=""):
    return f'<section><div class="tag">{title}</div>{content}{footer}</section>'


css = """
*{box-sizing:border-box}body{margin:0;background:white;color:#152942;font:26px/1.35 "Microsoft YaHei";font-variant-numeric:tabular-nums}
main{padding:24px;background:#f1f4f8;display:inline-block}header{background:#142b45;color:white;display:flex;justify-content:space-between;align-items:center;padding:16px 24px;font-size:31px;font-weight:bold}
.row{display:flex;gap:12px;margin-top:12px}section{background:white;text-align:center;flex:1;overflow:hidden}
.tag{height:52px;line-height:52px;font-weight:bold;background:#e0e8f1}img,svg{display:block;object-fit:contain;margin:auto}
footer{padding:12px 4px;font-weight:bold}.red{color:#b92f31}.green{color:#06675d}.muted{color:#617184}
aside{padding:18px 12px 0;display:flex;justify-content:space-around;font-weight:bold}
.missing{display:grid;place-items:center;background:#edf0f4;height:100%;color:#51627b;padding-bottom:52px}
.small .tag{font-size:25px;height:42px;line-height:42px}.mini{font-size:22px;line-height:1.48;padding:4px;white-space:nowrap}
.mini b{font-size:24px}.mini span{display:block} .mini strong{font-size:22px;color:#213751}
"""


def render(name, body, width):
    page.set_viewport_size({"width": width, "height": 1000})
    page.set_content(
        f'<meta charset="utf-8"><style>{css}</style><main style="width:{width}px">{body}</main>',
        wait_until="load",
    )
    page.evaluate(
        "async()=>{await document.fonts.ready;await Promise.all([...document.images].map(i=>i.decode()))}"
    )
    assert not page.evaluate(
        "()=>[...document.querySelectorAll('section,header,.mini,aside')].some(x=>x.scrollWidth>x.clientWidth+1)"
    )
    assert not errors, errors
    page.locator("main").screenshot(path=OUT / (name + ".jpg"), quality=95)


def case(t, c, i):
    r = rows[f"Task_{t:03d}/C{c:02d}"]
    h = r["hands"][i]
    g = gem(h)
    a = f"<header><span>{r['id']}　 /　{slots[i]}</span><span>V3　{labels[h['label']]}　　 Gemini　{g}</span></header>"
    a += '<div class="row">'
    for title, k in zip(
        ["源图 A", "目标 GT B", "目标骨架"],
        ["source_a", "target_gt_b", "target_skeleton"],
    ):
        a += wrap(title, pic(r["refs"][k], 370, 460))
    a += (
        wrap(
            "生成结果 · 蓝框为手位",
            pic(r["pic"], 370, 460, frame(r), [(h["box"], "#1859dc")]),
        )
        + "</div>"
    )
    a += '<div class="row">'
    a += wrap(
        "原始手位",
        pic(r["pic"], 370, 330, h["box"]),
        f"<footer>原裁宽 {h['box'][2] - h['box'][0]} px</footer>",
    )
    for v, title in zip(
        "ABC", ["HandCraft · 整图定位", "HandCraft · 原裁", "HandCraft · 扩框"]
    ):
        result = hc(h, v)
        a += wrap(
            title,
            pic(
                r["pic"],
                370,
                330,
                h["box" if v == "B" else "expanded"],
                detections(r, h, v),
            ),
            f'<footer class="{tone(result)}">{result}</footer>',
        )
    s = h["scores"]
    tips = h["count"]["tips"]
    count = "未计数" if tips is None else f"{len(tips)} 个指尖"
    a += f"""</div><aside><span>VBench　原裁 {s["vbB"][1]:.3f}　扩框 {s["vbC"][1]:.3f}</span>
    <span>CountHallu　{h["count"]["ready"]:.3f} · {count}</span><span>DeQA　{h["quality"]:.2f} / 5</span></aside>"""
    render(f"t{t:02d}c{c:02d}h{i}", a, 1580)


def atlas(t):
    group = [rows[f"Task_{t:03d}/C{c:02d}"] for c in range(1, 9)]
    r = group[0]
    a = f"<header><span>Task_{t:03d}　 /　8 张候选 · 32 个手位</span><span>H　HandCraft 整图　　V　VBench 原裁</span></header>"
    a += '<div class="row small">'
    for title, k in zip(
        ["源图 A", "目标 GT B", "目标骨架"],
        ["source_a", "target_gt_b", "target_skeleton"],
    ):
        assert all(z["refs"][k] == r["refs"][k] for z in group)
        a += wrap(title, pic(r["refs"][k], 298, 376))
    for z in group[:3]:
        a += wrap("生成 " + z["id"][-3:], pic(z["pic"], 298, 376))
    a += '</div><div class="row small">'
    for z in group[3:]:
        a += wrap("生成 " + z["id"][-3:], pic(z["pic"], 298, 376))
    a += (
        wrap(
            "读图顺序",
            '<div style="padding-top:52px;line-height:1.8">每列对应一个候选<br>每行对应一个手位<br>V3 指缝盲标<br>Gemini 融合项<br>H 类别与置信度<br>V 异常分</div>',
        )
        + "</div>"
    )
    for i in range(4):
        a += '<div class="row small">'
        for z in group:
            h = z["hands"][i]
            label, g, m = labels[h["label"]], gem(h), hc(h, "A", True)
            vb = h["scores"]["vbB"][1]
            foot = f"""<div class="mini"><b class="{tone(label)}">{label}</b><span class="{tone(g)}">Gemini　{g}</span>
            <span class="{tone(m)}">H　{m}</span><span class="{"red" if vb > 0.3232 else "green"}">V　{vb:.3f}</span></div>"""
            a += wrap(
                z["id"][-3:] + " · " + slots[i], pic(z["pic"], 222, 200, h["box"]), foot
            )
        a += "</div>"
    render(f"group{t:02d}", a, 1960)


def tip_panel():
    r = rows["Task_007/C04"]
    h = r["hands"][1]
    x, y = h["box"][:2]
    boxes = [
        ([n + offset for n, offset in zip(d["local"], [x, y, x, y])], "#e85722")
        for d in h["count"]["tips"]
    ]
    assert len(boxes) == 8
    render(
        "tips",
        '<header>Task_007/C04　 /　P1 右手　 ·　CountHallu 八个指尖框</header><div class="row">'
        + wrap("原始裁片", pic(r["pic"], 550, 480, h["box"]))
        + wrap("橙色为指尖检测框", pic(r["pic"], 550, 480, h["box"], boxes))
        + "</div>",
        1200,
    )


cases = [
    (
        2,
        1,
        0,
        "花束前，两只手的边界消失",
        "Gemini 指出横向手指两端都有指甲，看不出独立的左掌。V3 将 P1 两个手位都标为明显融合。两个框有重叠，计数时保留两个手位。HandCraft 整图没有给左手匹配到框，VBench 原裁异常分只有 0.021。",
    ),
    (
        1,
        4,
        2,
        "两根竖指挤成一条粗轮廓",
        "Gemini 报融合，V3 标为窄缝粘连。两者都发现了异常，对程度的描述不同。HandCraft 在原裁上报正常，置信度 0.580。",
    ),
    (
        1,
        2,
        0,
        "Gemini 写到了重影，融合项却填否",
        "看竖指右侧的细长重影。Gemini 在评语里提到这条重影，仍认为两根长指清晰。按事先选定的融合字段，这例算漏报。HandCraft 整图和扩框都报正常。",
    ),
    (
        2,
        7,
        2,
        "指尖分开，指根附近仍有窄缝",
        "Gemini 认为五指分开。V3 记录的是食指和中指下半段紧贴，边界发糊。两种本地检测器也都漏掉了这一处。这是共同样本中另一处 Gemini 漏报。",
    ),
    (
        1,
        1,
        1,
        "伸出的手指分开，卷曲指却糊成一团",
        "Gemini 的融合项为是，评语集中在卷曲指、掌面噪点和透底。V3 把指缝标为自然分开。按指缝计算是误报，复核整只手时仍值得看掌心。",
    ),
    (
        5,
        5,
        2,
        "正常并指触发两个本地告警",
        "HandCraft 整图报异常 0.703，VBench 原裁分 0.355，刚过阈值。Gemini 提到花枝高光和遮挡，未报融合。换成扩框，HandCraft 对同一手位改报正常。",
    ),
    (
        3,
        4,
        0,
        "交叉手臂挡住手指",
        "Gemini 认为手指受挤压、边界消失。V3 在遮挡下保留不可判。这次告警单独记录，既不增加命中，也不计误报。",
    ),
    (
        4,
        2,
        2,
        "正常对照，侧面手指自然重叠",
        "Gemini 描述了拇指、食指的指甲和后侧手指的遮挡。V3 认为指缝正常，两种本地检测器也都没有对整图或原裁的这个手位报警。",
    ),
    (
        2,
        2,
        2,
        "缺一根手指，剩下的指缝仍然自然",
        "V2 和 Gemini 都记录了缺指。V3 只看指缝，标为自然分开。HandCraft 扩框报正常 0.913，DeQA 也给了 3.79 分。仅靠指缝或画质会漏掉这类结构错误。",
    ),
    (
        7,
        4,
        1,
        "同一只手从异常 0.786 变成正常 0.834",
        "中指、无名指和小指的边界模糊。整图 HandCraft 和原裁 VBench 同时命中。HandCraft 原裁只有低于阈值的框，扩框后以较高置信度报正常。",
    ),
    (
        10,
        7,
        0,
        "整图能发现的第二处粘连",
        "V3 在食指和中指之间记录了肤色连接。HandCraft 整图报异常 0.731，两种裁法都报正常。VBench 原裁分 0.212，未达到告警阈值。",
    ),
    (
        6,
        3,
        1,
        "明显融合也会得到很低的异常分",
        "盲标记录拇指和其他手指扭在一起，边界消失。HandCraft 整图缺框，两种裁法都报正常。VBench 原裁和扩框的异常分均低于 0.04。",
    ),
]
idx = 0
errors = []
with sync_playwright() as pw:
    browser = pw.chromium.launch()
    page = browser.new_page()
    page.on("requestfailed", lambda r: errors.append(r.url))
    page.on(
        "request",
        lambda r: errors.append(r.url) if not r.url.startswith("file:") else None,
    )
    (OUT / "layout.html").write_text(
        '<!DOCTYPE html><meta charset="utf-8">', encoding="utf8"
    )
    page.goto((OUT / "layout.html").as_uri())
    for t, c, i, *_ in cases:
        case(t, c, i)
    tip_panel()
    for t in range(1, 11):
        atlas(t)
    browser.close()

# Feishu XML. Each image and CSV is embedded in the document by lark-cli.
blocks = []
prose = []


def heading(level, s):
    blocks.append(f"<{level}>{escape(s)}</{level}>")


def p(s):
    prose.append(s)
    heading("p", s)


def table(columns, body):
    def line(cells, k):
        assert len(cells) == len(columns)
        return (
            "<tr>"
            + "".join(f"<{k}><p>{escape(str(v))}</p></{k}>" for v in cells)
            + "</tr>"
        )

    blocks.append(
        "<table><thead>"
        + line(columns, "th")
        + "</thead><tbody>"
        + "".join(line(cells, "td") for cells in body)
        + "</tbody></table>"
    )


def image(name):
    assert (OUT / (name + ".jpg")).is_file()
    blocks.append(f'<img path="@./{name}.jpg" name="{name}.jpg"/>')


def example(n):
    t, c, i, title, note = cases[n]
    heading("h2", f"{t:03d} / C{c:02d} · {slots[i]}　{title}")
    image(f"t{t:02d}c{c:02d}h{i}")
    p(note)


def pos(c):
    return c["label"] in ("fused_fingers", "narrow_adhesion")


def unk(c):
    return c["label"] == "unassessable_occluded"


def stats(pool, key):
    alarm = [r for r in pool if r[key] in ("True", "alarm")]
    return (
        sum(map(pos, alarm)),
        sum(not pos(r) and not unk(r) for r in alarm),
        sum(map(unk, alarm)),
    )


def pct(a, b):
    return f"{a}/{b} · {100 * a / b:.1f}%" if b else "无可判告警"


metrics = load("output/evaluation_summary.json")
names = [
    "HandCraft 整图",
    "HandCraft 原裁",
    "HandCraft 扩框",
    "VBench 原裁",
    "VBench 扩框",
]
keys = ["spaceA", "spaceB", "spaceC", "vbB", "vbC"]
subset = [r for r in csvrows if r["task_candidate"] < "Task_006"]
assert len(subset) == 160 and stats(subset, "old_c1_fusion") == (8, 8, 2)
assert sum(map(pos, subset)) == 10 and sum(map(unk, subset)) == 59
assert sum(map(pos, csvrows)) == 22 and sum(map(unk, csvrows)) == 126
heading("title", "双人生成图的手画得好吗？Gemini 与本地检测器逐手对照")
blocks.append(
    '<callout emoji="🔎" background-color="light-blue"><p><b>同一批 40 张图里，Gemini 找出了 10 处指缝异常中的 8 处。HandCraft 和 VBench 在默认设置下都没有找到。</b> 但 Gemini 发出的 16 次可判告警中，有 8 次对应的指缝正常。建议把它的评语用作复核线索，暂不让任何一个模型直接淘汰图片或决定训练奖励。</p></callout>'
)
p(
    "本轮只检查生成手的外观。握拳、握物和并指本身不算错误。先判断能不能看清，再分别看指缝、缺指和纹理。文末有 10 张可放大的图版，覆盖 80 张候选和全部 320 个手位。"
)
heading("h1", "01　同样的 160 个手位，谁发现了指缝问题？")
p(
    "任务 001 至 005 每组有 8 张双人图。逐张核对整图与裁片的 SHA256 后，匹配到历史 Gemini C1 的 160 条记录。V3 盲标中有 10 处异常、91 处指缝正常、59 处不可判。后五组没有可配对的 C1 记录。"
)
comparison = []
for name, key in zip(
    ["Gemini C1 融合项"] + names, ["old_c1_fusion"] + [k + "_default" for k in keys]
):
    tp, fp, u = stats(subset, key)
    missing = sum(not unk(r) and r[key] in ("", "no_match") for r in subset)
    comparison.append(
        [name, pct(tp, 10), pct(fp, 91), pct(tp, tp + fp), f"{u}/59", f"{missing}/101"]
    )
table(["方法", "召回", "误报率", "精确率", "不可判告警", "可判但无结果"], comparison)
p(
    "召回率看异常中找到了多少，误报率看指缝正常时有多少告警。精确率只在盲标可判的告警里计算。无结果包括 Gemini 弃答或 HandCraft 没有匹配框。缺框的阳性计为漏报，缺框的阴性保留在分母里，不能当作模型认出了正常手。"
)
p(
    "Gemini 命中 2/2 处明显融合、6/8 处窄缝粘连。10 处异常全在任务 001 和 002，两个任务各命中 4/5。任务 001 占了 8 次误报中的 7 次。只有两个任务贡献了正例，80% 的召回率不能外推到其他场景。"
)
p(
    "历史 Gemini（gemini-helium-high）一次看同一候选的多张独立裁图、整图、源图、目标骨架和编辑要求。这里仅取 fused_or_merged 字段。它还可能指掌指相连或两只手融合。本地模型只看生成图或它的裁片，比较的是两套实际流程。"
)
heading("h2", "换成拼图或改读另一项，结果会怎样？")
table(
    ["历史记录 · 同 40 图", "命中 / 10", "误报 / 91", "精确率", "不可判告警 / 59"],
    [
        ["Gemini C1 · 分图，融合项", 8, 8, "50.0%", 2],
        ["Gemini C1 · 严重或期望分 ≤ 1", 8, 11, "42.1%", 5],
        ["Gemini B1 · 拼图，融合项", 0, 0, "无可判告警", 3],
        ["Glimmer C2 · 分图，融合项", 0, 0, "无可判告警", 1],
        ["MagicAssessor", 4, 10, "28.6%", 23],
        ["SDG-GRPO", 6, 42, "12.5%", 37],
        ["SDG-SFT", 7, 53, "11.7%", 47],
        ["HADM-L · 任意手部异常", 4, 40, "9.1%", 14],
    ],
)
p(
    "把 Gemini 的判断放宽到严重标记或低分，增加了 3 次指缝误报，没有多找出异常。历史拼图流程没命中这 10 处，单次对照无法确定缩图影响有多大。表中后四行沿用各自的历史规则，未重新训练或调阈值。"
)
heading("h1", "02　同一只手，为什么会判得不一样？")
p(
    "先看上排的源图 A、目标 GT B、目标骨架和生成图。蓝框标出历史手位。下排左侧是原裁片，其余三格依次展示整图检测框的局部放大、原裁检测、1.5 倍扩框检测。红框表示异常，绿框表示正常。框下数字是该类别的置信度。灰色低分表示没过 0.25，不参与告警。VBench 显示异常分，超过 0.3232 才告警。"
)
p(
    "图下的文字概括历史评语与盲标差异。P1 和 P2 沿用人物编号，左右以人物自身为准。历史生成流程用源图 A 和目标骨架作为图像条件，目标 GT B 原图供对照。这里按历史清单配图，未重新执行生成或逐次回放输入。本轮本地检测不使用 GT 或骨架评分。"
)
for n in range(8):
    example(n)
heading("h1", "03　检出缺指和判断指缝是两件事")
example(8)
p(
    "同一批 160 个手位，换用 V2 严重畸形盲标后，正例变成 4 处融合和 3 处缺指。3 处缺指在 V3 都是指缝自然。Gemini 的融合字段命中 4/4，数量异常字段命中 2/3。下表对 Gemini 使用历史严重判定，和前面的融合字段分开统计。"
)
v2 = [["Gemini C1 严重判定", "6/7", "18/153", "6/24 · 25.0%"]]
for name, key in zip(names, keys):
    d = metrics["historical"][key]["vs_v2"]
    v2.append([name, f"{d['tp']}/7", f"{d['fp']}/153", pct(d["tp"], d["tp"] + d["fp"])])
table(["方法", "严重异常命中", "其余手位告警", "精确率"], v2)
p(
    "Gemini 的另外 18 次严重告警中，V3 有 4 处窄缝粘连、5 处不可判。把这些都解释成正常手被误杀，会忽略两套标签覆盖的差异。"
)
heading("h1", "04　扩大到 80 张图，本地检测能筛掉多少异常？")
p(
    "加上 5 组困难样本，320 个手位中，18 处窄缝粘连、4 处明显融合、108 处自然分开、64 处正常并指、126 处不可判。80 张图里，18 张至少有一处指缝异常，8 张四个手位都可判且指缝正常，另外 54 张未发现指缝异常但有手位不可判。"
)
body = []
for name, key in zip(names, keys):
    s = metrics["split"]["all"][key]["default"]
    assert stats(csvrows, key + "_default") == (s["tp"], s["fp"], s["unknown_alert"])
    body.append(
        [
            name,
            pct(s["tp"], 22),
            pct(s["fp"], 172),
            f"{s['labels']['normal_closed_fingers'][0]}/64",
            f"{s['unknown_alert']}/126",
            f"{s['found']}/320",
        ]
    )
table(["输入", "召回", "误报率", "并指告警", "不可判告警", "有框或有分"], body)
p(
    "HandCraft 整图的 20 次漏报里，17 次没找到匹配框，3 次报正常。指缝正常的 172 个手位里，它只匹配到 56 个，其中 10 个报异常，比例为 17.9%。所有可判告警中只命中 2/12。VBench 对每个给定裁片都有分数，原裁命中 2/40 次可判告警。两者默认设置都漏掉了 4 个明显融合。"
)
p(
    "只要 HandCraft 整图或 VBench 原裁有一个告警就拦截，命中 3/22，误报 44/172。要求两者同时告警，命中 1/22，误报 4/172。前者要复核 47 个可判手位才能找到 3 处，后者会漏掉 21 处。"
)
for n in (9, 10, 11):
    example(n)
heading("h2", "换阈值、颜色通道和匹配方式")
p(
    "先用任务 002、007 共 16 张图选阈值，在误报率不超过 5% 时优先保留召回。下表只看其余 64 张图。这里的留出指没有参与选阈值，任务 006 的 C03 曾用于流程检查。"
)
table(
    ["64 张留出图", "阈值", "召回", "误报率"],
    [
        ["HandCraft 整图", "0.25", "1/14 · 7.1%", "9/130 · 6.9%"],
        ["HandCraft 整图", "0.60", "1/14 · 7.1%", "5/130 · 3.8%"],
        ["VBench 原裁", "0.3232", "0/14", "20/130 · 15.4%"],
        ["VBench 原裁", "0.60", "0/14", "0/130"],
    ],
)
p(
    "提高阈值减少了告警，没有多检出一处异常。进一步排除与历史实验重叠的任务 009，剩余 56 图上 HandCraft 整图阈值 0.60 命中 1/9，误报 3/111。"
)
p(
    "HandCraft 主实验按演示传 RGB 数组，改传 BGR 后，整图匹配从 76 增至 111，仍命中 2/22，误报增至 16/172。两种传法、两种裁法下，即使放宽到裁片内任意位置有异常框就算命中，阈值 0.25 下依然是 0/22。VBench 原裁从 BGR 换到 RGB，命中从 2 增至 3，误报从 38 降到 28，不可判告警从 8 增至 25。"
)
p(
    "整图匹配要求框中心落在原手位内，交并比至少 0.10。前两名交并比相差不到 0.05 时标为存疑，重复框不转给邻手。57 个手位与另一手位的交并比至少 0.5，不能把 320 个手位当成 320 只独立的手。剔除所有相交手位后，HandCraft 整图命中 2/11，两种裁图仍为 0/11。"
)
heading("h1", "05　指尖数量和纹理分能补上什么？")
heading("h2", "花朵也被算成了指尖")
image("tips")
p(
    "上图沿用任务 007 的 C04。CountHallu 给出的可计数分为 0.814，随后检出 8 个指尖，其中多个框落在花上。侧面的手指互相遮挡，仅凭框数不能判断多指。"
)
p(
    "320 张原裁片中，65 张达到 0.5 的计数门槛，其中 19 张在 V3 中指缝不可判，只有 5 张恰好检出五个指尖。其余 60 张不能据此判为畸形。这里缺少五指是否完整可见的独立标签。52 张非方形裁片仅在判断可计数时补边，指尖检测仍读取未补边的裁片。"
)
heading("h2", "DeQA 和 Gemini 哪些时候偏好不同？")
p(
    "DeQA-Score-Mix3 在 320 张原裁上的均分是 2.194/5。148 个手位有 Gemini 纹理分，两者的 Spearman 相关系数为 0.419。同任务同手位、Gemini 纹理分不同的 273 对候选中，DeQA 有 161 对排序一致、111 对相反、1 对同分，一致率为 59.0%。这是模型之间的一致性，缺少独立的人评画质分。"
)
table(
    ["任务 002 · P2 左手", "Gemini 纹理分", "DeQA", "V3 指缝"],
    [
        ["C02", "3", "3.785", "自然分开，V2 标缺指"],
        ["C04", "2", "3.512", labels[rows["Task_002/C04"]["hands"][2]["label"]]],
        ["C08", "2", "3.850", "自然分开"],
    ],
)
p(
    "放大附录任务 002 的第三行手位，比较 C02 和 C08。Gemini 更偏好 C02 的纹理，DeQA 略偏好 C08。两种分数都不能替代缺指检查。"
)
heading("h1", "06　下一轮怎么判一只手画得好不好")
p(
    "先保留遮挡和不可判。59 个参考不可判的手位里，Gemini 只有 13 次弃答，另外 44 次给出无融合、2 次报融合。若直接把无融合算作合格，会让大量看不清的手通过。"
)
p(
    "建议分别标注多指、缺指、粘连、关节比例、掌形与拇指、腕掌连接、手与人或物的接触边界。每项允许明确异常、未见异常、存疑、不可判。另记纹理和清晰度。下一轮应按任务留出新场景，安排独立复核，分别报告召回、误报和弃答。现有盲标只覆盖其中一部分。"
)
p(
    "本次复用历史 Gemini 记录，没有新增模型外发、修手或训练。评测依据为 V2 六组离线评分、V3 指缝盲标和双人手部形态与画质分项评测，复现实验版本 3b7b5cb9，历史对照汇总版本 ebb05976。"
)
heading("h2", "下载逐手分数和阈值扫描")
p(
    "逐手表按任务、候选和手位定位。spaceA、spaceB、spaceC 依次为 HandCraft 整图、原裁、扩框，vbB、vbC 为 VBench 原裁、扩框。old_c1_fusion 是 Gemini 融合项，前五组空值表示弃答，后五组没有记录。阈值表中 all 为全量，pilot 为选阈值样本，rest 为留出，strict 再排除任务 009。"
)
for f in ("hand_scores.csv", "threshold_metrics.csv"):
    data = (ROOT / "output" / f).read_bytes()
    assert locks["output/" + f] == sha256(data).hexdigest()
    (OUT / f).write_bytes(data)
    blocks.append(f'<source path="@./{f}" name="{f}"/>')
heading("h1", "附录　按任务逐手查看全部 80 张图")
p(
    "点击图版放大。上方是整图对照，下面按 P1 左、P1 右、P2 左、P2 右分行，沿同一行横向比较 C01 至 C08。H 表示 HandCraft 整图结果，V 表示 VBench 原裁异常分。红色表示对应字段报异常。任务 008 和 009 的历史清单缺失 GT，图版保留空位。"
)
titles = [
    "双指 V 与掌心细节",
    "花束前双手交叠和挥手",
    "交叉手臂与遮挡",
    "握持与搭肩",
    "握拳、单指与并指",
    "窄缝与局部融合",
    "花丛中的手与遮挡",
    "手臂异常场景",
    "肢体重叠场景",
    "握持和双手接触",
]
for t, title in enumerate(titles, 1):
    group = [c for c in csvrows if c["task_candidate"].startswith(f"Task_{t:03d}/")]
    assert len(group) == 32
    n = sum(map(pos, group))
    u = sum(map(unk, group))
    heading("h2", f"{t:03d}　{title}")
    note = f"指缝异常 {n} 处，正常 {32 - n - u} 处，不可判 {u} 处。"
    for name, key in [
        ("Gemini", "old_c1_fusion"),
        ("HandCraft", "spaceA_default"),
        ("VBench", "vbB_default"),
    ]:
        if t > 5 and name == "Gemini":
            continue
        tp, fp, _ = stats(group, key)
        note += (
            f"{name} 命中 {tp} 处、误报 {fp} 处。" if n else f"{name} 误报 {fp} 处。"
        )
    heading("p", note)
    image(f"group{t:02d}")
xml = "\n".join(blocks)
tree = ElementTree.fromstring("<doc>" + xml + "</doc>")
assert len(tree.findall("img")) == 23 and len(tree.findall("source")) == 2
(OUT / "report.xml").write_text(xml, encoding="utf8")
(OUT / "prose.md").write_text("\n\n".join(prose), encoding="utf8")
print(OUT, len(blocks), len(xml))
