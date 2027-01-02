"""Recompute the supervisor's dev/test dHash pairs and quarantine whole dev groups."""
from __future__ import annotations

from collections import Counter
from PIL import Image

from prepare_had import dhash, sha256, write_json, write_rows
from review import PHASH_MAX_DISTANCE

# One observation per row in the supervisor's frozen ordering (not a human sign-off).
OBSERVATIONS = """卷发与顺直发的肩像位置接近，发束和耳饰不同
书房写字与靠窗读书的光源方向不同
街道中两人迎面与林地单人摄影
街机厅人物与飞机舷窗人物
彩色青年正脸与黑白老年半侧脸
长发肖像与短发黑衣肖像，眼鼻和发型不同
眉眼位置近似，眼角、胡须和颈部衣物不同
书桌写作与短发棚拍
窗下阅读与短发棚拍
街机旁连帽衫与摄影机前女子
街机灯牌与男士侧脸
白色上衣相似，发际与眉形不同
不同发色与发卷走向
相近侧身像，发长、衣领与视向有差异
脸部位置接近，发梢和肩线不同
棕色长发与黑白短发肖像
西装男子手在画外与整理领带
短发肖像与长发肖像，额发和眼神不同
相近正脸，刘海与墨镜服饰不同
短发男士与棕色短发女子，脸转角度不同
长发束起与极短发，服饰相近
两幅黑白乱发肖像，发丝和上身衣领不同
同一厨房机位和双手撒料布局，头巾、手中食材和锅内内容改变
桌面开书与手捧书，窗户位置不同
双眼下垂的吹奏者与彩色短发肖像
吹奏乐器和装饰头带
厨师、鱼案、灶台和下刀手位接近，口罩及鱼块有差别
发髻与头饰，近侧手在颈边的位置不同
放大镜与短发棚拍
同一木屋前两人蹲地栽种，帽子、手套与花盆不同
眼镜写字者与室内电脑前人物
帽檐下执笔与正面持刷
黑白老者与穿红袍的写字者
案前制茶和制作编织器皿
室内屏幕与树下人群
霓虹电玩与帆船甲板
寿司台、灯罩、厨师持刀位置近似，口罩和食客变化
偏侧面托颈与正面举相机
女子托颈与短发男子侧颜
长发低头与短发正视
礼服舞台人物与工具柜前人物
裸色背景肖像与深色妆面
近似正脸，光色、眼神和发丝不同
相似卷发构图，发线和脸部角度有差异
卷发彩色肖像与年长黑白像
卷发和齐刘海，眼妆与衣领不同
青年西装男像与短发女士
西装翻领与皮夹克，脸转向不同
短发人像与黑白人群
不同刘海与头发轮廓，年龄有别
齐刘海正视与长刘海侧视
短发低头与编织头饰
颈侧手和头顶配饰位置不同
室内书桌和岩洞岩壁
树下野餐人数和位置改变
桌面布料与木制器皿
相同窗光、工作台近似，单人和双人布局不同
劳动场景相近，布匹和杯架不同
戴帽坐姿与背靠岩壁，主体位置有差异
乐器手和时尚头像
读书和短发半身照
放大镜和画框内肖像
插画持镜者与屋内阅读者
写字双手和听诊器
羽冠、面部方向和肩饰近似，笑容与羽毛细节不同
持圆扇与拱廊人物
器皿陈列与织机
制作玻璃器皿与户外施工
瓶口工具和舷窗
置物架与室外陶工
咖啡杯与木碗
工作台上杯与布料
发髻、杯子和背景货架不同
持琴弓和舷窗侧像
消防员与建筑工地
坐姿与立姿作画，画布朝向近似
暗室阅读与室内书桌
背向壁画的黑帽人物与侧脸老者，壁画旋纹相近
近景书桌与男士侧脸
街边灯带与棋桌群像
跳跃人像和倒立人物
葡萄园侧身人物和短发半身像
戴耳机的肖像和紫发头像
耳机与装饰帽饰
室内摊贩与户外聚餐""".splitlines()
SCENE_VARIANTS = {23, 27, 30, 37, 65}
SIMILAR_LAYOUT = {1, 7, 14, 15, 18, 19, 21, 22, 43, 44, 51, 78}
REVIEWED_PAIRS_SHA256 = "b8e3c03162642b72d865c399be487332f6f4d4762cb68c99b6896e8ce429949a"


def audit_pairs(population, report, root, audit):
    active = [r for r in population if not r["exclusions"]]
    dev = {r["image"]: r for r in active if r["split"] == "dev"}
    test = {r["image"]: r for r in active if r["split"] == "test"}
    # Independent exhaustive comparison, including pairs missing from the warning list.
    sealed = [(path, int(row["dhash64"], 16)) for path, row in test.items()]
    actual = {}
    for path, row in dev.items():
        code = int(row["dhash64"], 16)
        for other, key in sealed:
            distance = (code ^ key).bit_count()
            if distance <= PHASH_MAX_DISTANCE:
                actual[path, other] = distance

    pairs = report["pairs"]
    if len(pairs) != len(OBSERVATIONS) or len(actual) != len(pairs):
        raise ValueError("Review set changed. Repeat the visual comparison.")
    checked = set()
    reviewed = []
    for position, pair in enumerate(pairs, 1):
        left, right = pair["development_image"], pair["sealed_image"]
        first, second = dev[left], test[right]
        if (actual.pop((left, right)) != pair["distance"]
                or first["group"] != pair["development_group"]
                or second["group"] != pair["sealed_group"]):
            raise ValueError(f"Pair {position} does not match inventory")
        for row in (first, second):
            if row["image"] in checked:
                continue
            path = root / row["image"]
            with Image.open(path) as im:
                if sha256(path) != row["source_sha256"] or dhash(im) != row["dhash64"]:
                    raise ValueError(f"Source changed for pair {position}")
            checked.add(row["image"])
        if first["source_sha256"] == second["source_sha256"]:
            raise ValueError("Exact duplicate missed in original split")
        decision = "视觉差异明显"
        if position in SCENE_VARIANTS:
            decision = "疑似同场景变体"
        elif position in SIMILAR_LAYOUT:
            decision = "构图近似待判"
        reviewed.append(dict(pair, pair_number=position, ai_assessment=decision,
                             visual_evidence=OBSERVATIONS[position - 1],
                             human_decision=None, action="hold_entire_dev_group"))
    blocked = {item["development_group"] for item in pairs}
    if len(blocked) != 43 or actual:
        raise ValueError("Unexpected held group count or missing pairs")
    active_dev = [r for r in dev.values() if r["group"] not in blocked]
    write_rows(audit / "dev_test_pairs.jsonl", reviewed)
    write_rows(audit / "dev_held.jsonl", (r for r in dev.values() if r["group"] in blocked))
    write_rows(audit / "dev_eligible.jsonl", active_dev)
    result = {
        "pairs_reviewed_by_ai": len(reviewed), "human_verified": 0,
        "visual_assessments": Counter(r["ai_assessment"] for r in reviewed),
        "dhash_distances": Counter(r["distance"] for r in reviewed),
        "dev_groups_held": len(blocked), "dev_images_held": len(dev) - len(active_dev),
        "dev_groups_eligible": len({r["group"] for r in active_dev}),
        "dev_images_eligible": len(active_dev), "test_images_kept": len(test),
        "dev_test_pairs_within_threshold_after_hold": sum(
            row["development_group"] not in blocked for row in reviewed),
        "threshold": PHASH_MAX_DISTANCE, "images_rehashed": len(checked),
        "policy": "仅隔离开发组。评测前须复核，不读取封存答案，不自动解除隔离。",
    }
    write_json(audit / "dev_test_summary.json", result)
    return result
