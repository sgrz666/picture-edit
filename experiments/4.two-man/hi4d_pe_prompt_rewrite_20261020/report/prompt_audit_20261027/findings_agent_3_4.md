# 人工逐条审查结论 — batch_3 + batch_4（48 条，全部打开面板图核对）

## Q1 左右指派（核心问题）
- **SWAPPED（正文或几何上把 image3 指派给左侧人，而 left_source=B）：20/48**（batch3 10 条、batch4 10 条）。
- **SWAPPED_BY_TEMPLATE（正文没提左右，但 T7 前缀断言 image3=左侧人且为假）：5/48**（b3 n7/n14/n21，b4 n11/n18）。
- **CORRECT（指派与几何一致）：23/48**。SILENT / AMBIGUOUS_GEOMETRY：0 —— 所有条目都带 T7 假前缀断言，不存在"没提左右就免责"。
- 合计 **25/48（52%）存在左右身份互换**，其中 20 条是正文级实锤（blocker）。
- 与机器预判一致率 **26/48**。分歧明细：机器 7 条 `wrong_reversed`（b3 n5/n12/n19，b4 n2/n9/n16/n23）**全部被我推翻**——对照 src_cx 与面板①，image3 确在左侧，属误报；机器 7 条 `internally_contradictory` **全部实为 SWAPPED**；机器 7 条 `ambiguous` 中 5 条实为 SWAPPED（gap 均 >40 且源图可判）、2 条实为 CORRECT；机器 5 条 `wrong_template_only` 中 b4 n4 被我升级为正文级 SWAPPED（正文写了 "the woman in the grey T-shirt on the left in <image1>" 绑定 `<image3>`，而灰衫是 B）。

## Q2 交互描述
- `wrong_interaction` 2 条（b3 n12 hug01、b3 n22 hug22）：正文照抄**源图**的拥抱（"full front embrace"、"arms interlocked exactly as in <image1>"），而目标骨架/真值是分开站立（gap 119.8/77.0，is_contact=false）。
- `invented_contact` 5 条（b3 n17；b4 n6/n13/n14/n24）：编造真值中不存在的接触（如 b4 n13 "mutual back-to-back contact" 而目标两人相距 189.5px）。

## Q3 外观断言
- `appearance_mismatch` 2 条：b3 n10（"beige ribbed top" 实为灰衫且绑错骨架）、b4 n7（image3 是右侧金发男，正文称 "her"）。**gt_leak 0 条**——未发现写入目标服装的泄漏。

## Q4 违规/脏文本
- 无 `<image5>`/"fifth image"/目标照片引用，无 wh_ratio/ratio_follow 脚手架，无要求渲染骨架颜色（否定指令均正确）。
- 重写器元指令残留 2 条：b3 n19 "Describe only this interaction topology and limb kinematics **in English**."；b4 n2 "Describe only this physical interaction geometry."

## Q5 可用性
- `contradictory` 14 条：含姿势描述与所引骨架相反（b3 n5、b4 n19 把 pose_B 的举臂写给人物1=image3）、"crouch"后又称"stand"、b4 n11 自相矛盾的 "ignoring the target interaction"。

## 最严重原文摘录
1. b4 n4 (pose02_cam52_000104_000145)："Person 1 (the woman in the grey T-shirt on the left in <image1>) ... <image3>" —— 但①图红圈(A)=右侧白印花衫女子，src cx A=318.6 vs B=213.9；灰衫左女实为 image4。
2. b4 n21 (hug16_cam4_000030_000150)："Person 1 (<image3>, the man in the black shirt on the left)" —— image3=A 是右侧 cream 衫男（src A=329.5 vs B=181.4），衣服锚定反了。
3. b3 n2 (bend09_cam88_000024_000071)："Person 1 (left figure in <image1>, corresponding to <image3>) stands upright behind" —— pose_A 是蹲姿者，站姿在后者是 B；机器仅判 ambiguous。
4. b4 n13 (yoga00_cam4_000140_000033)："The two bodies are positioned close together at mutual back-to-back contact" —— 真值两人相距 189.5px 无接触，且 image3 被指派为左侧人（left_source=B）。
5. b3 n22 (hug22_cam4_000034_000096)："wraps his arms around her upper back ... exactly as in <image1>" —— 目标是分立无接触（is_contact=false），机器判 ok 漏检。

## 结论
Q1 身份互换是系统性缺陷（52%）：48 条里 `left_source=B` 的恰有 25 条，这 25 条**无一幸免**——20 条正文直接把 image3/person 1 写成"左侧人"（或用衣服/性别锚错边），5 条正文回避左右但 T7 前缀仍断言 image3=左侧人。`left_source=A` 的 23 条指派全部正确。T7_false_premise 前缀对所有 left_source=B 条目一律为假，应改为按几何事实表述或直接删去左右断言。
