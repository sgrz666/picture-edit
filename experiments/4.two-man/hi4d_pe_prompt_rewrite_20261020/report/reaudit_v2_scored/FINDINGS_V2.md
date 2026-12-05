# Hi4D 提示词库整改后复审（2026-10-28）

审的是**新生成**的那一份：`prompts/hi4d_{split}_prompts_v2.jsonl`，schema `hi4d_pei2i_q4_plan_a_v2`，
md5 test `08814361683bc90d844b65103349a444` / val `318f046d0a9943ce83d10a6df1faa08b` /
train `e7d38e5c0844862fb483dadbaa842de5`（目录内 v1/v2/`{split}.jsonl` 三份仍互为同内容）。
上一轮被判不合格的库已挪到 `prompts_backup_flawed_20261027/`、`records_backup_flawed_20261027/`。
6,600 条逐条重跑我的独立判据（`report/reaudit_v2_*`），join 零失败。

## 一、确实修好的部分（可核验）

| 项 | 上一版 | 这一版 |
|---|---|---|
| 编造接触（正文说接触、骨架最近点 >16 px） | 468（7.1%） | **208（3.2%）** |
| "照抄源图互动"措辞（`exactly as in <image1>` 等） | 154（2.3%） | **60（0.9%）** |
| 左右前提的**依据** | 无依据，写死 A=左 | 按源帧掩码质心实测 `left_actor`（`pe_rewrite_hi4d_q4_v2.py:335-345`），措辞改成"on the left **in `<image1>`**" |
| 交叉走位 | 完全没处理 | 记录 `is_crossed`，**134 条**——与我上一轮独立测得的 134 完全一致 |
| 净空契约字面项 | `<image5>` 0 | 仍 0 |

`left_actor=B` 共 **3,014 条（45.67%）**，与我上一轮独立测的"A 非源帧左侧 = 3,014"逐条吻合，
说明这套几何测量本身可信。

## 二、致命问题：重排只发生在"重写侧"，没有发生在"条件图侧"

新提示词写着（6,600/6,600 条都含这句）：

> `<image3>` guides person 1 on the left in `<image1>` and `<image4>` guides person 2 on the right in `<image1>`

重写模型确实按这个约定被喂图（`image3 ← pose_{left_actor}`）。**但真正训练用的装配器不认这个字段**：

- `scripts/data/assemble_qwen21_fixedpair_v5.py:129` 用 `for name,which in (('combined',None),('person_0',0),('person_1',1))`
  渲染 `<image3>/<image4>`，取的是**几何槽位 0/1**；
- 槽位 0 是谁？几何记录里 `source_person_ids = ['pair12:0','pair12:1']`、`source_masks` 指向
  `seg/img_seg_mask/4/0/` 与 `/4/1/`；
- 而 `scripts/data/prepare_qwen21_fixedpair_v5.py:207-208` 写明
  `person_mask_A = .../img_seg_mask/4/0/{frame}.png`、`person_mask_B = .../4/1/{frame}.png`
  ⇒ **槽位 0 = 跟踪身份 A = 恒定的 `<image3>`**。
- 全仓检索 `left_actor`：除重写脚本自己的 records/report 外，**0 个 .py 读它**。

⇒ 对 `left_actor=B` 的 **3,014 条（45.7%）**：提示词里 Person 1 的肢体描述来自 **B** 的骨架，
而训练时 `<image3>` 喂进去的是 **A** 的骨架。**文与图互换**，且比上一版更隐蔽——
上一版是"标签说错、描述与图一致"，这一版是"描述与图都不一致"。

亲眼核对的样本（`train_pair09_talk09_cam76_000001_000043`，`src_cx A=368.8 / B=182.7`）：

- 正文：`Person 1 (the left person in <image1>, matching the skeleton in <image3>) … both arms lowered and extended slightly outward`；
  `Person 2 (the right person … <image4>) … both arms fully extended toward Person 1, one hand reaching to Person 1's shoulder`。
- 面板：③`<image3>`=pose_A 是**双臂前伸搭肩**那个（右侧人），④`<image4>`=pose_B 才是**双臂外展下垂**的左侧人。
  ⇒ 正文给 `<image3>` 的姿态，实际画在 `<image4>` 上。

我的独立判据在同一份库上的量化：`WRONG_binding 2,302（34.9%）`、`contradictory_text 1,740（26.4%）`、
`ok 2,511（38.0%）`；**test 划分 449/600 = 74.8% 仍是错的**（上一版 75.8%，基本没动）。
其中 4,489 条正文自己不提左右，错误断言全部来自那句 100% 注入的固定前缀。

### 2.2 总体级铁证：提示词自己点名的骨架颜色（1,356 条）

合并骨架恒为 **A=红、B=蓝**（500 条抽样 494 条成立）。若重写模型看到的 `<image3>` 真是
`pose_{left_actor}`，那么提示词里"`<image3>` 是 X 色骨架"的 X 必须等于 `left_actor` 的颜色。
全量测（`scripts/audit_v2_colour_witness.py`）：

| 写法 | `left_actor=A` | `left_actor=B` |
|---|---|---|
| `the red skeleton … <image3>` | **716** | 20 |
| `the blue skeleton … <image3>` | 21 | **599** |

**1,315 / 1,356 = 97.0% 自洽**。剩下 41 条我逐条看过：多数其实是颜色绑在 `<image4>` 或 `<image2>` 上
（例 `Person 2 (the right woman in <image1>, matching the red skeleton in <image4>)`，`left_actor=B` ⇒ 完全自洽），
另有个别是衣服颜色（`blue top`）被我的窗口抓到。**按 `<image3>` 绑定的颜色断言，一致率实为 100%。**

⇒ 不需要看图也能证明：文本是照着"重排后的 `<image3>`"写的；
而装配器恒发槽位 0 = 身份 A。两者在 `left_actor=B` 的 3,014 条上必然分叉。


### 2.1 三路人工逐张开图复核（144 条）：推论成立，零反例

96 条（batch 1–4）与 48 条（batch 5–6）三路独立复核，逐张打开面板判定
"Person 1 的肢体描述落在 ③pose_A 还是 ④pose_B"，合并结果：

| `left_source` | n | 描述落在 ③（正确） | 描述落在 ④（文图不符） | 都不符 | 不可判 |
|---|---|---|---|---|---|
| A | 72 | **60** | **0** | 3 | 9 |
| B | 72 | **0** | **54** | 3 | 15 |

**零反例**：`left_source=A` 无一错绑，`left_source=B` 凡可判者**全部**互换，
且 Person 2 一侧完全镜像。不可判的 18 条是"没有逐人描述"或"两侧描述雷同"，其中
`b5n5`/`b6n16` 是 127–130 词的**纯模板无姿态内容**提示词（本身也是缺陷）。

同批复核还独立给出：字面像素数值 **78/144（54%）**（与我全量测的 53.4% 吻合）、
否定与真值矛盾 **17/144（11.8%）**、互动描述错/照抄源图 **17/144（11.8%）**、
交叉走位 3 例**全部写对**（与我"0 条写反"一致）。


**最硬的自证**：1,295 条提示词自己点名了骨架颜色。⑤ 合并骨架里恒为 **A=红、B=蓝**，于是——
`left_source=B` 的样本写 `matching the **blue** skeleton in <image3>`（蓝是 pose_B），
`left_source=A` 的样本写 `matching the **red** skeleton in <image3>`。
同一句话里既说 `<image3>` 又说"蓝色"，而训练喂进 `<image3>` 的永远是红色那张。
另有 `b1-20` 把服装写死：`dark gray T-shirt and black shorts (<image3>, left)`，图上深灰衫是 B。

## 三、整改新引入的污染：QC 数值被写进提示词

| 污染 | 条数 | 占比 | 例子 |
|---|---|---|---|
| 正文出现字面像素数值（含 `7.8-pixel` 连字符写法） | **3,522** | 53.4% | `standing 9.8 pixels apart per the ground truth` |
| 直接回显自己的 `min_keypoint_distance` | **288** | 4.4% | `The two persons must be in direct physical contact at a distance of 3.3 pixels` |
| **点名骨架颜色**（新类，也是 §二 互换的自证） | **1,295** | 19.6% | `matching the blue skeleton in <image3>`（蓝恒为 pose_B） |
| 硬否定条款（`no physical contact / no hug / remain separated`） | **2,820** | 42.7% | `The two persons remain separated with no physical contact, no hug, and no touch between them, matching the skeleton geometry exactly` |
| 上述否定且实测骨架**确实接触**（最近点 ≤16 px） | **1,270** | 19.2% | 同上一条，实测 7.3 px |
| ≤5 px 仍写"无接触" | 496 | 7.5% | 实测 3.6 / 4.5 px |
| `matching the skeleton geometry exactly` 一类元断言 | 113 | 1.7% | — |

（第一版把像素数值判成 2,480 / 37.6%，是正则漏了 `N-pixel` 连字符写法，已被人工复核纠正后重测。）

134 条 `is_crossed` 的措辞实测（`scripts/audit_v2_gates_and_crossing.py`）：
**87 条正确说明交叉、47 条完全没提、0 条写反**；反向对照下 6,466 条未交叉的对子里
有 **8 条写了 "crossed"**（假交叉）。

### 3.1 最严重的一条因果：新加的"防抄源图"护栏把 21% 的库推向了反向

整改在指令里加了第 1 条护栏：
`Describe ONLY the target interaction shown in the skeletons. DO NOT copy any hug, hold, or contact from <image1> if the target geometry indicates they are separated!`

而 `scripts/audit_v2_fact_contradiction.py` 实测：

- 流水线自己注入 `The two persons are in direct physical contact (N pixels)`（`min_keypoint_distance ≤ 20 px`）的对子共 **4,668 条**；
- 其中 **1,391 条（29.8%，占全库 21.1%）**最终提示词反而写着
  `The two persons remain separated with no physical contact, no hug, no hold …`。
- 样本全部集中在同一序列，距离 4.9–7.4 px（两人确实贴着）：
  `test_pair00_hug00_cam4_000026_{000079,000087,000095,000100,000104,000109}`。

⇒ 模型把"别抄源图接触"过度执行成"否认接触"。注入的事实与最终文本**互相矛盾**，
而装配环节没有任何一致性门。

### 3.2 注入的距离数值本身是对的（这点要给好评）

`scripts/audit_v2_distance_crosscheck.py`：我从 `target_pose_{A,B}_npy` 独立复算最近点距离，
与库里 `min_keypoint_distance` **6,600/6,600 一致**（绝对差 min/median/p90/max =
0.0 / 0.02 / 0.05 / 0.05 px），只有 2 条会跨档。
所以 §3.1 的矛盾不是量测错，是**文本没跟自己的事实对齐**。

### 3.3 声明的 45–80 词约束实际没被执行

指令要求 Person 1 / Person 2 的姿态描述写 45–80 词，实测 `pose_words`：
**区间内仅 41/6,600（0.6%）**，<45 词 656 条，**>80 词 5,903 条**（min 10 / max 379）。


根因：整改把"接触距离""是否交叉"作为事实喂给模型，模型于是**把数值和否定原样写进指令**。
扩散模型无法执行"3.3 像素"，而"no hug"对 7 px 的拥抱帧是反向指令。

## 四、为什么你的审查脚本没抓到（`scripts/audit_v2_geometry_and_contact.py`）

1. **左右这项是循环论证**：`true_left` 由源帧掩码算出，`recorded_left = r['left_actor']` 是流水线
   用**同一批掩码**写进去的字段 ⇒ 两者必然相等。脚本**一次都没有读 `compiled_prompt_inference` 的文本**，
   也没有核对"实际喂进 `<image3>` 的是哪张图"，所以它报 `Correct 6600/6600` 无法证伪任何东西。
   （我的判据读文本 + 读下游槽位，得到 45.7% 矛盾。）
2. 接触这项只分 `>50 px` 与 `≤20 px` 两档，**20–50 px 整段不统计**；且 `≤20 px` 分支
   直接记 `correct_contact`，**不检查正文有没有说"无接触"**——正是我上面 1,270 条矛盾的方向。
3. `min_keypoint_distance` 取的是**记录里自带的数**（生成侧写的），脚本没有从 npy 复算；
   阈值 50 px 与我用的 16 px 不同，`[Was 468 (7.1%)]` 那句对比不是同口径。
4. 泄漏打印把比例**硬编码成 `(0.00%)`**（第 233-234 行），即使计数非零也会显示 0.00%。
5. `FORBIDDEN_LEAK` 漏掉 `target reference pose / target reference for / unseen target / ground truth`
   等说法（上一版这类有 63 条）；`META_LEAK` 只有 4 条固定短语，抓不到
   `at a distance of N pixels`、`remain separated with no physical contact` 这类新污染。
6. `Ambiguous (centroids within 2px)` 用 2 px 容差；我实测源帧质心差 <20 px 的有 42 条、<50 px 的 628 条。
7. 结尾"Average Word Count … (Optimal high-density sweet spot)"是无判据的正面评价；
   实测 min 112 / 中位 251 / max 481，**666 条 <150 词**（契约要求 220–350），50 条 >350 词。

## 五、另一处会直接炸的接缝

`scripts/data/prepare_qwen21_fixedpair_v5.py:46` 仍钉 `hi4d_pei2i_q4_plan_a_v1`，
而新库是 `_v2`。**直接复现该校验（只读）已确认会抛错**：
两条被钉的 pair 都得到 `schema_ok=False sha_ok=True -> would RAISE`
（`scripts/audit_v2_gates_and_crossing.py` 输出），`data/selection.json` 里锁的 `prompt_sha256` 也全部失效。
（现在还没炸是因为 fixed-pair pilot 只用到 2 条，且几何缓存 `geometry_v3_v3/pairs.jsonl` 只有 2 行——
全量条件数据尚未装配，所以现在改顺序代价最低。）

## 六、建议的最小修法

1. **让条件图跟着 `left_actor` 走**（比重跑重写便宜得多，且文本已经是按这个约定写的）：
   装配器把 `person_0_pose` 取 `pose_{left_actor}`、`person_1_pose` 取 `pose_{right_actor}`，
   合并骨架 `<image2>` 不变。改完必须逐条断言
   "正文里 Person 1 的姿态 == 实际喂进 `<image3>` 的那张骨架"。
2. **QC 数值一律不进文本**：删掉 `at a distance of N pixels`、`no physical contact / no hug` 类
   注入（2,480 / 2,820 条），接触事实只用来**筛选**或写成"两人手臂相触/相距一臂"这类可执行措辞。
3. **47 条 `is_crossed` 未提交叉**（另 8 条未交叉却写 "crossed"，一并查）；
   按 §二 的槽位修法解决后，这类目标侧措辞最好整体不再出现。
4. 把 v5 的 schema pin 升到 `_v2` 并重锁 `selection.json` 的 sha。
5. 把"读文本 + 读实际喂图"的两条判据固化成 `assemble` 之后的门禁；
   现在这份 `audit_v2_geometry_and_contact.py` 不能当放行依据（§四 第 1 条）。

## 七、材料

- 我的独立判据重跑：`report/reaudit_v2_geom/`（几何+一遍文本）、`report/reaudit_v2_scored/`（打分/145 面板/6 批人工材料）、
  `report/reaudit_v2_claim2/`（断言硬判据）、`report/reaudit_v2_contact/`（接触，16 px 同口径）、
  `report/contamination_20261028/`（数值与否定污染）
- 新脚本：`scripts/audit_contamination_20261028.py`、`scripts/audit_v2_shape_20261028.py`、
  `scripts/probe_geometry_slot_identity.py`、`scripts/run_reaudit_v2.sh`
- 人工逐条看图（144 条 × 新库）：`report/reaudit_v2_scored/findings_v2_agent_*.{json,md}`
