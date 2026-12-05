# 逐条看图核对：batch_3 + batch_4（48 条，全部真实打开面板）

## 结论：推论成立，且在本样本内 0 反例

| Q1（Person 1 的肢体描述实际对应哪张骨架） | left_source=A (23 条) | left_source=B (25 条) |
|---|---|---|
| `MATCHES_IMAGE3`（文图一致，正常） | **20** | **0** |
| `MATCHES_IMAGE4_instead`（文图不符，坐实推论） | **0** | **20** |
| `MATCHES_NEITHER`（重写模型自己看错骨架） | 1 (b3n21) | 0 |
| `UNCLEAR`（正文无逐人描述，或两人描述互为镜像无法绑定） | 2 (b3n23, b4n14) | 5 (b3n13/18/22, b4n1/16) |

- **推论被支持：20 条**（`left_source=B` 且 Q1=`MATCHES_IMAGE4_instead`）。
- **推论被推翻：0 条。** 20 个可判定的 `left_source=B` 条目 100% 出现 Person 1↔④ / Person 2↔③ 的整体互换；20 个可判定的 `left_source=A` 条目 100% 绑定正确。分组与 Q1 结果完全共线，不是噪声。
- Q2 与 Q1 同向：`left_source=B` 的 20 条里 Person 2 的描述全部落在 ③（pose_A），即两张引导图被**同时反向**绑定。
- 旁证：多条正文自带骨架颜色标签（如 b4n13 "the upright standing posture of the **blue** skeleton in `<image3>`"、b3n20 "the **blue** skeleton in `<image2>`/`<image3>`"）。⑤ 里蓝色恒等于 pose_B，所以这些句子在面板内自相矛盾——描述的是 B，却标在 `<image3>` 上。
- Q5：48 条中只有 1 条真发生源/目标左右互换（b3n17，src B 左 → tgt A 左），提示词**正确**写了 "has crossed over to the right side"。交叉走位本身没漏，但它的姿态绑定仍然是反的。

## 最严重摘录（原文 + 图上事实）

1. **b3n22 `train_pair16_hug16_cam4_000150_000120`**：正文 "separated by a small gap of about **3.1 pixels and no physical contact, embrace, or hug** copied from `<image1>`"。② 真值：两人**正面紧抱、脸贴脸**，⑤ 骨架躯干重叠。提示词命令模型摧毁目标姿态。
2. **b4n9 `train_pair14_hug14_cam4_000028_000066`**：正文 "remain separated with **no physical contact, no touching hands, and no embrace**"。② 真值：女方双臂绕男方颈、男方双臂绕其背，标准拥抱。绑定本身是对的（A 组），坏在硬否定与真值矛盾。
3. **b4n2 `val_pair22_kiss22_cam4_000080_000043`**：正文 "their hands must touch directly at that point, with **zero gap and no embrace, no hug**"。② 真值：**接吻 + 全身贴合拥抱**。把接吻降级成指尖接触，还额外禁止拥抱。
4. **b4n1 `train_pair16_hug16_cam4_000030_000043`**：正文 "no embrace, no held hands, and no copy of the hugging contact **shown from the target interaction**"（句子本身已坏）。② 真值：互相搂肩。且两人描述互为镜像，Q1/Q2 无法绑定。
5. **b4n6 `train_pair10_argue10_cam52_000149_000098`**：绑定反了（女方高举的手臂在 ④，正文挂在 `<image3>` 上），同时 "remain separated with **no physical contact, no touching hands, and no embrace**" 与 ② 中男方贴身接触矛盾。
6. **b3n21 `val_pair22_game22_cam4_000050_000020`**（唯一 `MATCHES_NEITHER`，A 组）：正文 "Person 1 stands upright with **arms lowered and relaxed at his sides**"，但 ③ 与 ④ 都没有垂下的手臂，② 里男方双手抬在胸前。这是重写模型自身读错骨架，与绑定缺陷无关。

## 其他量化

- Q3 像素污染：`pixel_number` 26 条 + `both` 1 条 = **27/48 (56%)** 含字面像素数值（如 "at a 7.8-pixel proximity"、"clear separation of 148.8 pixels"、"6 pixels of separation." 这种残句）。`negation_wrong` 4 条，`none` 17 条。
- Q4：`wrong_interaction` 4 条（b3n22、b4n1、b4n2、b4n9，全部是"禁止拥抱"型）；**未发现任何一条照抄 `<image1>` 的互动**（无 "exactly as in `<image1>`" 类表述），44 条互动描述与 ② 一致。
- 另有 4 条正文完全没有逐人姿态描述（b3n13/18/23、b4n14 中前 3 条 <140 词），提示词退化为纯模板，`<image3>/<image4>` 的角色说明成了唯一信息。
