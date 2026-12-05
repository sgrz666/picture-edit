# 人工逐条审查结论 — batch_5 + batch_6（48 条，全部对照面板图）

## Q1 左右指派总览
- **19/48 条判 SWAPPED**（正文自身把 `<image3>`/person 1 指派给错误的源图人物，或把姿势/性别/衣服绑到错误骨架上）；
  **4/48 条判 SWAPPED_BY_TEMPLATE**（正文无左/右断言，仅 T7 前缀造假）；**2/48 条 AMBIGUOUS_GEOMETRY**；**23/48 条 CORRECT**。
- 即 **23/48（48%）存在左右身份错误**；全部 48 条都带 T7_false_premise 模板，其中 left_source=B 的 24 条模板前缀全部为假（23 条据此判错，1 条 b6n5 因源图重叠 12px 判 AMBIGUOUS）——等于命令左边的人做右边那个人的姿势。
- 与机器预判一致率仅 **22/48（46%）**。机器漏报最重的一类：正文自身也写反的 SWAPPED 被判成 `wrong_template_only`/`internally_contradictory`/`ambiguous`（b5n7/n8/n10/n14/n15/n21/n24、b6n4/n7/n11/n12/n18/n19/n21 共 14 条机器低估）。
- 机器 7 条 `wrong_reversed`（b5n6/n13/n20、b6n3/n10/n17/n24）经面板核实**全部是 CORRECT**——left_source=A 且朝向描述与几何一致，属机器误报。

## 严重度分布
blocker 22、major 4、minor 7、clean 15。

## Q2-Q4 关键发现
- 真值泄漏/违规 3 条：b6n5 "match the resulting pose to the **target reference photograph**"（生成器永远看不到目标照片）；b5n19 要求 "**preserving each skeleton's original limb coloring, joint markers, and the black background of <image2>**"（命令画出骨架，且与结尾否定指令自相矛盾）；b6n1/n3 "smiling expression" 属骨架不可推的编造（轻）。
- 编造接触/互动 5 条：b5n4（GT 是拥抱却写 "no body contact"）、b5n7、b5n19、b6n10（无接触却写 "arms interlocked"）、b5n5（"toward the pole" 编造背景物）。
- b5n15 全文只描述**源图**的背抱姿势，完全没描述目标骨架姿态，指令不可能产出目标帧。
- 脏文本：b5n6 "ignoring the target interaction" / "Describe only this interaction geometry."（PE 脚手架残留）；b5n20 句子截断 "as shown in the skeletons, and."；b5n14 "no clothing, identity, or background description" 与随后 boilerplate 直接互斥。

## 最严重原文摘录
1. b5n8（dance28_000081_000105）："Person 1 (**the woman on the left** in <image1>) ... Person 2 (**the man on the right** in <image1>)" —— 源图左为女(B)、右为男(A)，image3=A，性别与身份双双绑反。
2. b5n21（bend09_000024_000118）："Person 1 (**the standing figure**, matching <image3>) ... Person 2 (**the crouching figure**, matching <image4>)" —— 骨架③是蹲者、④是站者，姿势整对调。
3. b6n5（fight01_000080_000038）："...and **match the resulting pose to the target reference photograph**" —— 直接引用生成器不可见的目标照片。
4. b5n19（kiss22_000054_000006）："Re-render the two skeletons of <image2> ... **preserving each skeleton's original limb coloring, joint markers, and the black background**" —— 要求渲染骨架本身。
5. b6n21（argue10_000149_000118）："Person 1 (**left skeleton** in <image3>) stands in a near-upright stance ... Person 2 (**right skeleton** in <image4>) leans back" —— image3 实为右侧且正是后仰者，标签与姿势双重反。

## 结论
两批合计 48 条中 23 条（48%）左右身份指派错误（含 19 条正文自身也写反），机器预判仅 46% 与人工一致、且 7 条 wrong_reversed 为误报；另有 2 条硬性违规（引用目标照片、要求渲染骨架）。含 left_source=B 的样本在 T7 模板下系统性不可用，建议整批回炉或至少按人工结论重打 Q1 标签。
