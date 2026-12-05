# 人工逐条审查结论 — batch_1 + batch_2（48 条，面板图全部逐张开过）

## Q1 左右指派（核心问题）
- **23/48（47.9%）身份互换**：19 条 `SWAPPED`（正文自己断言 image3=左侧人）+ 4 条 `SWAPPED_BY_TEMPLATE`（正文没提左右，只有 T7 前缀闯祸）。23/48 判 `CORRECT`，2 条 `AMBIGUOUS_GEOMETRY`。
- **相关性是完美的**：23 条互换全部满足 `left_source=B`；`left_source=A` 的 25 条里 **0 条互换**（23 CORRECT + 2 中 1 条 ambiguous）。即错误 100% 由"跟踪身份 A 落在画面右侧"触发，`T7_false_premise` 出现在 **48/48**，是系统性错误前缀，不是模型偶发幻觉。
- **机器预判只有 22/48（45.8%）与我一致**。23 条互换里机器只抓到 13 条（56.5%），漏掉的 10 条被打成 `internally_contradictory`(7) 和 `ambiguous`(3)。
- 交叉表（机器 verdict → 我的 Q1）：`WRONG_swapped` 7→6 SWAPPED+1 SWAPPED_BY_TEMPLATE（**7/7 方向正确**）；`wrong_template_only` 7→3 模板级+3 正文级（机制判轻）+1 误判；`ok`/`ok_silent` 13→12 CORRECT+1 漏判；**`wrong_reversed` 7 条全是假阳性（7/7 实为 CORRECT）**，成因是把 "facing right" 解析成 "on the right"；**`ambiguous` 7 条里没有一条是真几何歧义**（4 CORRECT / 3 SWAPPED）。
- `gap_npy<40` 共 4 条，只有 b1n6（源图质心差 26.4 px、前后叠立）真的不可判；b1n10/b2n19/b2n20 源图分别差 72.6/222/41.1 px，左右可判，我按源图轴下了确定结论。

## Q2 交互描述
11/48 有问题：**9 条 `invented_contact` + 2 条 `wrong_interaction`**。共同模式是把 `<image1>` 里的接触（拥抱/抓手/摸脸）当成目标拓扑写进正文，而 `<image2>` 合并骨架显示两人相距 165–296 px、双臂下垂。`action`/`family` 标签本身没被误读，无虚构第三人或虚构球类物体（basketball28 两条都没提球，符合"不新增物体"）。

## Q3 外观断言
44/48 属实，**0 条真值泄漏**（HI4D 目标帧与源帧同人同衣，无"目标才有的衣服"可泄）。4 条 `appearance_mismatch` 全是互换的连带症状：把 `<image3>`（男）称 "the woman/her"、把 `<image4>`（女）称 "the man/his"（b1n15、b1n23、b2n6、b2n23）。b2n4 用 "the one reaching out with an extended arm in <image1>" 做身份锚点，锚到了 B。

## Q4 违规/脏文本
**0/48 命中。** 无 `<image5>`、无 "fifth image"、无指向目标照片的措辞；无 `wh_ratio` / `ratio_follow` / "Output standard JSON" 残留；无 "wait," / "Let me redo" 式自言自语；无要求渲染骨架颜色。48/48 都带 "do not render any skeleton lines or guide colors"，按契约这是正确的否定指令，未计缺陷。

## Q5 可用性
25/48 不自洽：23 `contradictory` + 1 `dangling` + 1 `duplicated`。三类硬伤：(a) 同一人被同时称为 left 与另一骨架的 pose 源；(b) 正文描述源姿势却声称是目标姿势（b1n21 只描述 `<image1>` 的牵手，从未给出目标舞蹈抱持）；(c) 自我取消的指令（b2n8）。

## 严重度
19 blocker / 9 major / 4 minor / 16 clean（batch_1 9 blocker、batch_2 10 blocker）。

## 最严重的 5 处原文
1. b1n2 `train_pair01_fight01_cam52_000001_000046`：**"The left person (brown hair, dark grey T-shirt, black shorts) adopts the posture from <image3>"** — 灰T黑裤那位是蓝圈 B（src cx 131.6），`<image3>` 是 A（cx 372.5，右侧）。外观写对了、姿势源指错了。
2. b2n16 `train_pair09_bend09_cam88_000071_000006`：**"Person 1 (the standing man in the blue polo, referencing <image3>) ... Person 2 (the crouching man in the patterned shirt, referencing <image4>)"** — 面板③是蹲姿骨架、④是站姿骨架，两人都被绑到对方的姿势参考上。
3. b1n19 `test_pair00_hug00_cam4_000109_000031`：**"using the isolated poses of <image3> (left person) ... The two bodies press chest-to-chest at close embrace distance"** — 双重缺陷：A 在源图右侧，且目标帧相距 295.9 px、双臂下垂，根本没有拥抱。
4. b1n15 `train_pair14_dance14_cam16_000149_000128`：**"Person 1 (left figure in <image3>) ... her right arm raised ... Person 2 (right figure in <image4>) ... his right arm raised"** — 侧位与性别同时反转，`<image3>` 是右侧那位男性。
5. b2n8 `train_pair12_fight12_cam16_000011_000080`：**"Render only the physical interaction geometry ... with no clothing, identity, background, or rig elements described"** 紧跟在 **"Preserve both individuals' facial identities, hairstyles, clothing, and the studio background from <image1>"** 之前 — 唯一一条模型自造的元指令，与后句直接互斥（此条左右本身是对的）。

## 整改优先级
先删/改 `T7_false_premise` 前缀（48/48 命中，可一次性消掉 4 条纯模板级互换，并让剩余 19 条正文级互换失去"左右"依据）；再在正文级互换的 19 条里把 `<image3>`/`<image4>` 与"left/right"解绑、改用骨架自身可见特征或干脆只说 "the skeleton in <image3>"；`invented_contact` 的 9 条需按 `<image2>` 实际间距重写接触句。机审的 `wrong_reversed` 与 `ambiguous` 两个标签当前不可用于放行：前者 0/7 命中，后者 0/7 名副其实。
