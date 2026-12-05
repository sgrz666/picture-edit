# 逐条看图核对结论（agent 覆盖 batch_1 + batch_2，共 48 条，全部打开面板人工判定）

## 推论判定：**成立**（在可判别的样本里无一例外）

| Q1（Person 1 的肢体描述对应哪张骨架） | left_source=A (26 条) | left_source=B (22 条) |
|---|---|---|
| MATCHES_IMAGE3（文图相符） | **19** | **0** |
| MATCHES_IMAGE4_instead（文图不符，坐实推论） | 0 | **17** |
| MATCHES_NEITHER | 1 (b1-6) | 1 (b2-9) |
| UNCLEAR（正文无肢体描述，或两侧描述雷同/骨架过似） | 6 | 4 |
| 合计支持推论 predicts_mismatch_confirmed | 0 | **17** |

- 反向证据同样干净：A 组 19/19 全部正确绑定，B 组凡能判别者 17/17 全部互换（Q2 完全镜像：A 组 19 条 MATCHES_IMAGE4，B 组 17 条 MATCHES_IMAGE3_instead）。**没有任何一条推翻推论。**
- 自然实验（骨架颜色自述，6 条）：⑤/① 实测 A=红、B=蓝。left_source=B 的 4 条全部写 "matching the **blue** skeleton in `<image3>`"（b1-5/13/15、b2-16），left_source=A 的 2 条全部写 "**red** skeleton in `<image3>`"（b2-3/20）——重写模型拿到的 `<image3>` 确实是左侧人（=B 时为 pose_B），而装配器恒发 pose_A。
- 其余 Q3/Q4/Q5：像素数值污染 27/48；硬否定与真值矛盾 4 条（b1-6、b1-9、b1-24、b2-11，全部是"target 实为接触却写 no physical contact"）；互动描述错 4 条；交叉走位仅 1 条（b1-10），且**描述正确**（"crosses over to the right side"），Q5 无系统性缺陷。

## 最严重摘录（原文 → 图上事实）

1. **b1-3** `train_pair09_talk09_cam76_000001_000043`（B 在左）："Person 1 (the left person in `<image1>`, matching the skeleton in `<image3>`) remains on the left side, standing upright with both arms lowered and extended slightly outward" → ③ pose_A 是双臂前举去抓对方肩/胸的人（② 中花衬衫男），④ pose_B 才是双臂下垂外张（蓝 polo 男）。生成器按此文会把"垂臂站"贴到 A 骨架上。
2. **b1-20** `train_pair01_fight01_cam52_000035_000003`（B 在左）："keeping the person in the **dark gray T-shirt and black shorts** (`<image3>`, left) on the left and the person in the **blue T-shirt and red shorts** (`<image4>`, right)" → ①/② 实测深灰衫=B、蓝衫红裤=A，而 `<image3>` 训练时喂的是 pose_A（蓝衫红裤）。服装身份写死，绑定反了。
3. **b1-23** `train_pair10_argue10_cam52_000136_000111`（B 在左）："Person 1 (left, **the woman** …) follows the `<image3>` skeleton: standing upright with legs apart … arms bent at the elbows held low at her sides" → ③ pose_A 是男性、双臂屈在腹前、腿交叉；④ pose_B 才是直立垂臂的女性。
4. **b2-14** `train_pair09_bend09_cam88_000001_000075`（B 在左）："Person 1 … `<image3>` … upright leaning posture … legs in a staggered stance" vs "Person 2 … `<image4>` … legs in a wide staggered stance with **one knee bent**" → ③ pose_A 明显屈膝下蹲，④ pose_B 直立；蹲/站被派给了相反的骨架。
5. **b1-6** `train_pair09_hug09_cam28_000046_000082`（最严重的语义反向）："zero embrace, zero held hands, and zero body contact, exactly following the separated limb geometry of `<image3>` and `<image4>`" → ③④ 两具骨架双臂都抬到肩/头高（环抱形），② 真值是面对面紧抱；把"目标"写成了"分离"。

## 建议（供上游决策，不改动被审文件）
装配侧与重写侧的槽位定义必须统一：要么 `assemble_qwen21_fixedpair_v5.py` 改按 `left_actor` 出 `<image3>/<image4>`，要么重写阶段改喂 `pose_A` 并把 "person 1 on the left" 从模板里去掉（改为按跟踪身份表述）。同时清理 27 条像素数值与 4 条与真值矛盾的硬否定。
