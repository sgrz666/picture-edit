# Hi4D 全量数据集最终提示词逐条审查（2026-10-27）

审查对象：`experiments/4.two-man/hi4d_pe_prompt_rewrite_20261020/prompts/hi4d_{split}_prompts_v2.jsonl`
里训练实际消费的 `compiled_prompt_inference` 字段，共 **6,600 条**（test 600 / val 600 / train 5,400）。

- `prompts/` 目录下 `hi4d_*_prompts_v1.jsonl`、`hi4d_*_prompts_v2.jsonl`、`{split}.jsonl` 三份 **md5 完全相同**，
  所以"最终合成"只有一种内容，命名冗余。
- 消费方确认：`scripts/data/prepare_qwen21_fixedpair_v5.py:44` 直接读 `prompts/hi4d_train_prompts_v2.jsonl`，
  取 `r['compiled_prompt_inference']`（同文件 `:50`）。
- 与配对清单 `datasets/Hi4D_pilot_v1/final_manifests/pairs_1500_{split}.jsonl` 按
  (pair, action, camera_id, source_frame_id, target_frame_id) 连接，**join 失败 0 条**。

## 结论先说

**主要问题不是文笔，是左右归属被系统性写反。**

契约（`scripts/pe_rewrite_hi4d_q4.py:56-88`、实验 README 第 2 节）规定
`<image3>` = person 1 = **左侧人** 的独立骨架、`<image4>` = person 2 = **右侧人**。
但 `<image3>` 实际喂的是 `target_pose_A`、`<image4>` 是 `target_pose_B`（`pe_rewrite_hi4d_q4.py:336`
的 `image_keys` 顺序），A/B 是 Hi4D 的**跟踪身份**，与左右无关。

于是每条提示词都带着一个由数据流水线注入的**固定错误前提**：
`T7_false_premise` = "`<image3> guides person 1 on the left and <image4> guides person 2 on the right`"
出现在 **6,600 / 6,600 条（100%）**。

## 一、几何真值：谁在左

三种独立量法交叉核对（逐人关键点 `target_pose_*_npy`、逐人分割掩码 `target_person_mask_*`、
实际渲染的骨架 PNG `target_pose_*`），三者判定不一致的只有 **6 条（0.09%）**。

| 事实 | 条数 | 占比 |
|---|---|---|
| A（=`<image3>`）在源帧与目标帧都偏左 | 3,506 | 53.1% |
| A 在两帧都偏右 | 2,960 | 44.8% |
| 源帧与目标帧左右互换（两人交叉走位） | 134 | 2.0% |
| 三种量法不一致（不可判） | 6 | 0.09% |

补充检查（`report/supplement_20261027/`）：

- 源帧两人掩码 IoU **中位数 0.0、p90 0.0**，6,600 条全部 < 0.05 ⇒ 分割掩码互不重叠，
  "源图左侧那个人"是**可判定的**，不是模糊量。
- 源帧质心水平间距：中位 109 px，p10 49 px；< 20 px 的只有 42 条（0.6%）。
- `<image2>` 合并骨架**确实包含两个人**：6,600/6,600 条对 A、B 独立骨架的墨迹覆盖率均 > 0.5。

## 二、提示词自己怎么说（逐条判定）

判据：把"同一名词既被称作 left/right、又被绑到 `<image3>`/person 1"视为硬断言；
子句级匹配（`the left <noun>` / `the <noun> on the left`），避免"一句话里同时描述两个人"造成的误判；
正文无断言时回落到注入模板的断言。

| 判定 | 条数 | 占比 | 含义 |
|---|---|---|---|
| `ok` | 2,925 | 44.3% | 断言与几何一致 |
| `WRONG_binding` | 2,663 | **40.3%** | 提示词命令"源图左侧的人"去做 `<image3>` 的姿势，而 `<image3>` 是**右侧那个人**的骨架 ⇒ 身份/动作互换 |
| `contradictory_text` | 935 | 14.2% | 同一句话里既说 image3 是左又说 image3 是右 |
| `wrong_wording_only` | 77 | 1.2% | 按源帧绑定正确，但把目标帧位置说成另一侧（对应 134 条交叉走位） |

正文侧写法分布：5,528 条（83.8%）正文自己不提左右（错误前提全部来自注入模板），
112 条正文也断言 left，25 条正文断言 right（与模板冲突），935 条正文自相矛盾。
**正文与注入模板直接冲突 960 条（14.5%）。**

### 2.1 按 split：test 划分受伤最重

| split | n | `WRONG_binding` | `contradictory_text` | `ok` |
|---|---|---|---|---|
| test | 600 | **455（75.8%）** | 55 | 90 |
| val | 600 | 174（29.0%） | 74 | 352 |
| train | 5,400 | 2,034（37.7%） | 806 | 2,483（+77 措辞错） |

⇒ 用来算指标的那 600 对里，四分之三的提示词把两个人的动作说反了。
任何基于这份 bank 的 test 评测（含 PCK/身份互换率一类）都不能当作模型能力的读数。

### 2.2 那 6 条"量法不一致"不是测量误差

全部集中在同一目标帧 `pair01/fight01/cam52` 的 `000080`：A 与 B 的关键点质心
分别 246.6 / 246.9 px，**间距 0.3 px**（掩码 261.0 vs 248.9、骨架 PNG 265.2 vs 248.3）。
即两人在该帧几乎完全重叠，"谁在左"在数据本身就是退化的，不是判据不稳定。


### 按动作族（`WRONG_binding` 是按序列成片出现的，不是随机噪声）

| family | n | WRONG_binding | ok | contradictory |
|---|---|---|---|---|
| argue | 300 | 239 | 0 | 61 |
| backhug | 100 | 96 | 0 | 4 |
| bend | 300 | 209 | 6 | 8 |
| dance | 800 | 349 | 350 | 101 |
| fight | 700 | 326 | 245 | 129 |
| hug | 1400 | 351 | 831 | 218 |
| jump | 300 | 277 | 0 | 23 |
| pose | 100 | 94 | 0 | 6 |
| taichi | 100 | 97 | 0 | 3 |
| talk | 1800 | 537 | 985 | 278 |
| yoga | 100 | 86 | 0 | 14 |
| basketball | 100 | 0 | 100 | 0 |
| game | 100 | 0 | 92 | 8 |
| highfive | 300 | 0 | 236 | 64 |
| kiss | 100 | 2 | 80 | 18 |

`argue / backhug / bend / jump / pose / taichi / yoga` 这 7 族**一条都没有正确绑定**（ok=0），
`basketball / game / highfive` 三族**一条都没有错**。
说明 A/B 的左右关系由**编舞**决定，同一序列内恒定——所以这是可以用几何一次性修掉的系统性偏差。

### 原文实证（`WRONG_binding`，几何 `left_source=B` 即 A 在右侧）

- `test_pair00_taichi00_cam4_000003_000079`：
  "Person 1 (**the man on the left**, referencing his isolated skeleton in `<image3>`) squats low …;
  person 2 (**the woman on the right**, referencing her isolated skeleton in `<image4>`) mirrors them"
  ⇒ 实测 A（=`<image3>`）是右侧的人，"左侧的男人"其实是 B。
- `test_pair00_taichi00_cam4_000069_000043`：同一族、同一序列，写法与错法完全一致。
- `test_pair00_yoga00_cam4_000001_000063`：证据词 `male` 同时绑定 left 与 `<image3>`。

## 二·B、互动内容是否与目标骨架一致（接触断言）

人工复核发现"提示词描述的是**这一序列**的动作、不是**这一帧**的几何"，于是全量量化：
用 A、B 两人在目标帧关键点的最近距离判定是否真的接触（阈值 16 px），与提示词的接触措辞对比
（`report/contact_20261027/`，脚本 `scripts/audit_contact_claims.py`）。

| 判定 | 条数 | 占比 | 说明 |
|---|---|---|---|
| `ok_contact` | 3,632 | 55.0% | 断言接触且骨架确实接触 |
| **`contact_invented`** | **468** | **7.1%** | 断言拥抱/环抱/贴合，但两人骨架最近点**中位相距 77.8 px**、p90 154 px、最极端 **250.5 px**（512 画布上几乎一左一右） |
| `ok_apart` | 222 | 3.4% | 明说分立无接触，几何也分立 |
| `apart_claimed_but_touching` | 22 | 0.3% | 说无接触而骨架重叠 |
| 含"照抄源图"措辞（`exactly as in <image1>` 等） | 154 | 2.3% | 例 `test_pair00_hug00_cam4_000034_000096`：`wraps his arms around her upper back … exactly as in <image1>`，而目标 `is_contact=false`、两人分立 |

最典型的编造接触（同一序列 `pair00/hug00/cam4`，源帧 109/150，目标帧 26/29/31…）：

- `test_pair00_hug00_cam4_000109_000029`：正文 `wrap around`，实测两人最近关键点 **250.5 px**。
- `test_pair00_hug00_cam4_000109_000026`：正文 `embrace`，实测 **249.8 px**。
- `test_pair00_hug00_cam4_000150_000029`：正文 `embrace`，实测 **250.5 px**。

⇒ 根因是指令模板把动作标签 `({action})` 直接喂给重写模型（`pe_rewrite_hi4d_q4.py:81`
"use it together with the skeletons to understand the true interaction ({action})"），
模型于是按标签叙事而不是按该帧骨架描述。

**控制组（避免误判）**：另有 2,256 条被窄词表判成"该接触却没提接触"，
逐条用宽词表复核后 **2,256/2,256 全部含接触措辞**（`hands meeting`、`palms touch`、
`arm across the shoulder` 等），故**不计为缺陷**。

**清单自带的 `target_is_contact` 布尔不可信**：与实测最近距离对比，
`flag=False 但几何接触` 810 条、`flag=True 但几何不接触` 94 条，合计 **904/6,600（13.7%）不一致**。
本节的判定一律用实测距离，不用该布尔。



## 三、其它契约项

### 3.1 有多少字是模板、多少字是模型写的

五段固定文本在 **6,600/6,600 条（100%）** 中原样出现：

| 模板 | 命中 |
|---|---|
| `P5` `<image2> defines the combined dual-person spatial layout, while <image3> guides person 1 on the left and <image4> guides person 2 on the right` | 6,600（**错误前提就在这里**） |
| `P4` `Re-pose both individuals into the target interaction:` | 6,600 |
| `P1` `Preserve both individuals' facial identities, hairstyles, clothing, and the studio background from <image1> without identity swap` | 6,600 |
| `P2` `letting fabric folds, shadows, and contact occlusions adapt naturally to the new pose` | 6,600 |
| `P3` `Do not add new objects, do not copy appearance from the pose guides, and do not render any skeleton lines or guide colors` | 6,600 |

模板占每条提示词总词数的比例：**30–40% 有 3,776 条，40–50% 有 2,685 条**（其余 139 条落在 20–60% 之外）。
也就是说模型真正写出来的互动描述只占每条的 55–70%，而"全库最后 170 个字符完全相同"。

### 3.2 雷同度

- 正文完全重复：**0 条**（无模板塌缩到同一句的情况）。
- 开头 160 字符相同：666 条落在 209 个组里，最大组 36 条（`On <image1>, re-pose the two people to match the dual-person interaction topology defined by the skeletons in …`）。
- 结尾 170 字符相同：6,600 条（= 上面的 `P1+P2+P3` 尾块）。

### 3.3 `<image2>` 其实用颜色编码了身份，提示词完全没用

抽样 500 条（test 250 + train 250）对合并骨架按色相分离质心：

- **A=红、B=蓝** 在 494/500 条成立（6 条 train 样本相反，与"三种量法不一致"的 6 条同源）。
- 骨架墨迹几乎全部落在红/蓝两类（`ink_is_two_colours` 500/500）。
- 提示词里引用这个颜色线索的：test **0/250**、train **4/250**。

⇒ 数据侧已经有一个比"左侧人"更稳的身份线索，但契约反而要求"不要渲染骨架线色"，
提示词也没有利用。

### 3.4 违规与脏文本

| 检查 | 命中 | 说明 |
|---|---|---|
| `<image5>` / "fifth image" 残留 | **0** | 净空契约的字面项通过（旧版 16.2% 提 fifth image 的问题在这一版已不存在） |
| 提到"目标照片/target reference" | 63（0.95%） | 例：`using the target interaction as the target reference pose`、`transferring only the pose geometry from the target reference photograph`、`matching the target reference photo's arrangement` ⇒ 生成器看不到该图，属违规指代 |
| **元指令残留**（对模型的指令漏进生成器提示词） | 85（1.3%） | `Describe only this interaction geometry, limb kinematics, head tilt, gaze…`、`Output only this interaction description in English.`、`…and output only the interaction topology on the target body configuration` |
| **反向指令：叫生成器忽略外观/身份** | 26（0.4%） | `Render only this interaction geometry; ignore all clothing, socks, shoes, identities, and the green studio background`、`…ignore clothing, identity, background, and any other content. Preserve…`——同一条提示词后半段又要求保留身份，自相矛盾且方向危险 |
| PE 脚手架残留（`wh_ratio` / `Output standard JSON`） | 10 | |
| 模型自言自语残留（"wait," / "Let me redo"） | 7 | |
| 要求第三人 / 额外人物 | 9 | |
| 把骨架描述成有颜色（真正的颜色泄漏） | 2 | 注：`do not render any skeleton lines or guide colors` 这类**否定指令是正确的**，不计为缺陷（先前统计把 6,600 条全误判为此项，已修正判据） |
| 词数越界（<150 或 >350） | 28 | 中位 240 词，最短 120，最长 493 |
| 图像引用越界（引用 1–4 之外） | 0 | |
| 两人描述整句雷同 | 0 | |
| "镜像描述两个人"（`mirror*` 措辞） | 535（8.1%） | person 2 的姿势写成"与 person 1 镜像"，对非对称互动等于没描述 |
| 用"the other person / the first person"相对指代 | 573（8.7%） | 身份已经错位时这类指代不可解 |

对照控制项（**不算缺陷**，列出以免误读）：`transferring only the interaction geometry and limb kinematics`
这类说法 344 条，属正常表述；动作标签词不在正文出现（如 `talk` 族 1,518/1,800 不含 talk/converse）
也不算错——互动是用肢体词描述的，不是用标签词。

## 四、修复建议（按代价从低到高）

1. **改数据准备，不改文本**：在出 `pairs_1500_*.jsonl` 时按**源帧**质心 x 重排 A/B，
   使 `target_pose_A` 恒为源图左侧人的骨架。需要换位的比例 = A 非源帧左侧 = **3,014 / 6,600（45.7%）**。
   代价：骨架/深度/法线/掩码路径成对交换，提示词必须**重跑**（因为正文里的肢体描述是照着
   当时那张骨架写的，换位后描述会张冠李戴）。
2. **重跑重写**：把 `SYSTEM_SUFFIX_5IMG` / `INSTRUCTION_TEMPLATE_5IMG` 里"person 1 = 左侧人"
   换成**逐对注入的几何事实**（该对谁是左、谁是右，或直接给身份词），
   并删掉注入模板 `T7_false_premise`。全量 6,600 条按 README 实测吞吐约 50 分钟。
3. **交叉走位的 134 条**：源帧左右 ≠ 目标帧左右，任何"左侧人"式表述都会错。
   这 134 条要么按身份词描述，要么直接剔除（占比 2%，对训练影响可控）。
4. **先加门禁再重跑**：把本次的三量法左右判定 + 断言抽取固化成测试，
   接在 `assemble` 之后；否则下一轮重写还会带同一个前提。

## 五、人工逐条复核（144 条，全部逐张看面板图）

三路独立复核，每路 48 条（`review_batches/batch_{1..6}.json` + `panels/`，
结论落 `findings_agent_{1_2,3_4,5_6}.{json,md}`）。

| 轴 | 结果 |
|---|---|
| Q1 左右指派 | **SWAPPED 58 + SWAPPED_BY_TEMPLATE 13 = 71/144（49.3%）身份指派错**；CORRECT 69（47.9%）；AMBIGUOUS_GEOMETRY 4 |
| Q2 互动是否描述对目标 | `invented_contact` 17 + `wrong_interaction` 7 + `invented_object` 1 = **25/144（17.4%）与目标骨架不符** |
| Q3 外观断言是否属实 | `appearance_mismatch` 12/144（8.3%），**全部是左右互换连带的性别/衣服绑反**；真值外观泄漏 **0 条**（Hi4D 源帧与目标帧同人同衣，结构上没有泄漏面） |
| Q4 违规/脏文本 | 硬违规 2 条：`match the resulting pose to the target reference photograph`（指向生成器不可见的图）、`preserving each skeleton's original limb coloring… and the black background of <image2>`（命令渲染骨架，且与结尾否定指令互斥）；另有句子截断 1 条（`as shown in the skeletons, and.`）、互斥条款 1 条 |
| Q5 整条是否可用 | **不自洽 50/144（34.7%）**：47 contradictory + 2 dangling + 1 duplicated |
| 严重度 | blocker 61、major 23、minor 14、**clean 仅 46（31.9%）** |

人工与机器判据的一致性（关键校准）：

- **二遍判据（`claim2`，子句级名词绑定 + 模板兜底）与人工在硬判定上一致 125/128（97.7%）**：
  `WRONG_binding`↔`SWAPPED` 64 条、`ok`↔`CORRECT` 61 条，**没有一条方向相反**。
  分歧只在机器的 `contradictory_text` 桶（15 条中人工判 8 正确 / 7 互换）——即"文本自相矛盾"类需要肉眼定侧。
- **一遍判据（句子级左右投票）不可用于放行**：与人工一致仅 70/144（48.6%）。
  两路复核都独立指出同一成因：把 "**facing right**"（朝向）解析成 "**on the right**"（站位），
  导致 `wrong_reversed` 出现整批假阳性。本报告不引用一遍数字。
- 人工还纠正了机器的一处低估：14 条正文自己就把性别/衣服/姿势绑到错误骨架，
  机器只给了 `wrong_template_only` / `contradictory` / `ambiguous`。
  ⇒ 全量 40.3% 的 `WRONG_binding` 是**下界**，实际含正文级绑反的条目更多。

人工发现的、机器判据覆盖不到的新模式（已回灌全量扫描，见第二节 B 与 3.4）：
"照抄源图互动"154 条、"编造接触"468 条、元指令残留 85 条。

## 六、总体判定

**这份最终合成的 Hi4D 提示词库不符合交互要求，且存在大面积"弄混"，不能用于训练或评测。**

1. **弄混是系统性的**：40.3%（下界）的条目命令"源图左侧的人"去做右侧那个人的姿势；
   test 划分 75.8%；另有 14.2% 文本自相矛盾。人工复核 49.3% 判身份指派错。
2. **互动内容不忠实于该帧骨架**：7.1% 编造了目标里不存在的身体接触（最极端两人相距 250 px 仍写 "embrace"），
   2.3% 直接照抄源图互动。
3. **契约的字面项反而是干净的**：`<image5>`/"fifth image" 0 条、引用越界 0 条、真值外观泄漏 0 条、
   正文零完全重复。问题不在"泄漏"，在"绑定"。
4. **文本被模板稀释**：五段固定文本 100% 出现、占每条 30–50% 词数，其中就含那句错误前提。

## 七、材料位置

- 逐条判定：`report/prompt_audit_20261027/audit_items_scored.jsonl`（6,600 行，含几何、模板、正文）
- 左右断言硬判据：`report/claim2_20261027/claim2_items.jsonl`、`claim2_summary.json`（本报告引用的是这套数字）
- 接触断言核对：`report/contact_20261027/contact_items.jsonl`、`contact_summary.json`
- 几何补充检查（掩码重叠、合并骨架完整性）：`report/supplement_20261027/`
- 人工逐条复核：`report/prompt_audit_20261027/review_batches/batch_{1..6}.json`（144 条分层抽样）、
  `panels/`（147 张 5 格证据图：源图带 A/B 圈注、目标真值、`<image3>`、`<image4>`、`<image2>`）、
  `findings_agent_{1_2,3_4,5_6}.{json,md}`
- 一遍粗判（仅留档，不作为结论依据）：`report/prompt_audit_20261027/audit_report.md`、
  `report/audit_smoke2/`、`report/audit_full_20261027/`
- 审查脚本（均在 `scripts/`）：`audit_prompt_geometry.py`（几何+文本一遍）、
  `audit_report_20261027.py`（模板识别/打分/面板/分批）、`audit_claim2_20261027.py`（断言硬判据）、
  `audit_contact_claims.py`（接触断言 vs 关键点最近距离）、
  `audit_supplement_20261027.py`（掩码重叠与合并骨架）、`audit_color_convention.py`（骨架着色约定）

