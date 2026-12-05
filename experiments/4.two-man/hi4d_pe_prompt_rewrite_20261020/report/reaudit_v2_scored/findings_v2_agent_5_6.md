# 批次 5-6 逐条看图核对（48 条，面板全部逐张开图判读）

**推论成立，且无反例。** 面板 ③=pose_A、④=pose_B；判读只比姿态本身（举哪只手、蹲/站、腿型、躯干朝向）。

## Q1 分布对照（Person 1 / `<image3>` 一侧的肢体描述实际对应哪张骨架）

| left_source | n | ③ pose_A（正确） | ④ pose_B（文图不符） | 都不符 | 判不清 |
|---|---|---|---|---|---|
| A | 23 | **21** | **0** | 1 (b5n20) | 1 (b6n2) |
| B | 25 | **0** | **17** | 2 (b5n12, b6n5) | 6 |

Q2（`<image4>` 一侧）镜像一致：left_source=A 时 23/23 描述 ④；left_source=B 时 17 条描述 ③、0 条描述 ④。
`predicts_mismatch_confirmed` = **17 条支持**，**0 条推翻**；其余 8 条 ls=B 属判不清/都不符（见下）。
ls=B 组里 **没有任何一条** Person 1 描述落在 ③ pose_A 上 —— 缺失的 8 条全是"两骨架姿态太接近"或"整条 prompt 没写人"（b5n5、b6n16 只有 127-130 词模板），不是反证。

## 其他维度
- Q3：字面像素数值污染 24/48（含 b6n20 断句成 `Re-pose both individuals into the target interaction: 2 pixels and no physical contact...`）；否定与真值矛盾 8 条（ls=B 5 条、ls=A 3 条）。
- Q4：照抄源图互动 4 条、互动写错 5 条；Q5：48 条里只有 b5n24 真发生左右换边，且提示词正确写了 "swapping their screen positions / crosses over to the right side"（换边说明不是问题，身份绑定才是）。

## 最严重的 5 条（原文 + 图上事实）
1. **b6n5 train_pair16_hug16（ls=B）**：正文 "arms ... held away from the other person" + "without any embrace, hold, or physical contact"；② 真值是两人胸贴胸完全抱住，③④ 骨架都是手臂环到对方背上 —— 描述的是 ① 源图（两人分立、手垂体侧），文与图双双不符。
2. **b5n2 test_pair02_pose02（ls=B）**：P1 "legs slightly apart, left arm raised outward and upward ... right arm lowered" 逐字对应 ④ pose_B（③ 才是抬腿那位）；且 "no embrace, no hold, and no physical contact" 与 ② 中两人肩身相靠互搂直接矛盾。
3. **b6n8 test_pair00_hug00（ls=B）**：P2 "one arm extended forward and upward toward Person 1's shoulder area ... front knee bent" = ③ pose_A；同时写 "remain separated with no physical contact, no embrace, no hand-holding"，而 ② 是带手搭背的拥抱。
4. **b5n23 train_pair01_talk01（ls=A）**：绑定正确，但 "standing separated with no physical contact between them, each standing alone in their own upright stance" 与 ② 中左侧男手臂搭在右侧男肩上、躯干接触矛盾 —— 这类否定错误与换序无关，ls=A 也在发生。
5. **颜色自证（b6n3 / n11 / n13 / n23，全部 ls=B）**：正文写 "the blue skeleton in `<image3>`" / "the red skeleton in `<image4>`"，而 ⑤ 合并图约定红=A、蓝=B、`<image3>`=pose_A —— 重写模型确实是被喂了 B 的骨架当作 image3，才把 image3 说成蓝色。

## 结论
`left_actor=B` 时"提示词 Person 1 描述 B、训练 `<image3>` 喂 A"的错位在这 48 条里可复核为 **17 条坐实、0 条反证**（另 8 条因描述过于泛化或整条无人体描述而无法判读，不构成反证）。同时暴露两个独立缺陷：否定与真值矛盾（8 条，其中 ls=A 组 3 条，与换序无关）、字面像素数值污染（24 条）。
