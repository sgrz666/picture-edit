
---

## 6. 2026-10-27 全量逐条审查：`<image3>` 的左右前提被系统性写反

审查材料在 `report/prompt_audit_20261027/`（`FINDINGS.md` 是结论，
`audit_items_scored.jsonl` / `report/claim2_20261027/claim2_items.jsonl` 是逐条判定，
`panels/` 是 147 张 5 格证据图）。审查脚本 4 个，都在 `scripts/audit_*.py`。

**结论：这份 bank 不能直接用于训练或评测。**

第 2 节写的"`<image3>`: 目标 B 人物 1 独立骨架（左侧人）"与数据实际不符：
`pe_rewrite_hi4d_q4.py:336` 的 `image_keys` 顺序是
`[source_rgb, target_pose_combined, target_pose_A, target_pose_B, target_rgb]`，
所以 `<image3>` 恒等于**跟踪身份 A** 的骨架，与左右无关。
而注入到每条提示词里的固定句
`<image2> defines the combined dual-person spatial layout, while <image3> guides person 1 on the left and <image4> guides person 2 on the right`
在 **6,600/6,600 条**中原样出现。

按三种独立量法（关键点 npy / 分割掩码 / 骨架 PNG，互相不一致的只有 6 条，且那 6 条是两人质心间距 0.3 px 的真重叠帧）实测：

- A 在源帧与目标帧都偏左：3,506 条（53.1%）；都偏右：2,960 条（44.8%）；两帧之间左右互换：134 条（2.0%）。
- 逐条比对"提示词把 `<image3>` 说成哪一侧"与几何：
  **`WRONG_binding` 2,663 条（40.3%）**——提示词命令"源图左侧的人"去做 `<image3>` 的姿势，
  而 `<image3>` 是右侧那个人的骨架，等于身份/动作互换；
  `contradictory_text` 935 条（14.2%）；`ok` 只有 2,925 条（44.3%）。
- **test 划分最严重：600 条里 455 条（75.8%）错绑**，val 29.0%，train 37.7%。
  ⇒ 用这份 bank 算出来的任何 test 指标都不是模型能力的读数。
- 错绑按动作族成片出现：`argue / backhug / bend / jump / pose / taichi / yoga` 7 族 ok=0；
  `basketball / game / highfive` 3 族 WRONG=0。同一序列内 A/B 的左右关系由编舞决定、恒定不变，
  所以这是可一次性用几何修掉的系统性偏差，不是随机噪声。

其它实测（顺带记录，避免下次重复查）：

- 净空契约的字面项通过：`<image5>` / "fifth image" 残留 **0 条**；但 **63 条**用
  "target reference photograph / target reference pose" 等说法指代生成器看不到的目标图。
- 五段固定文本（含上面那句错误前提）在 100% 条目中出现，占每条词数 **30–50%**；
  全库最后 170 字符完全相同。正文零完全重复。
- PE 脚手架残留 10 条、模型自言自语残留 7 条、要求第三人 9 条、词数越界 28 条（中位 240 词）。
- `<image2>` 合并骨架其实按身份着色（抽样 500 条：A=红、B=蓝 494 条成立），
  而提示词几乎从不引用这个线索（test 0/250、train 4/250）。

修法（按代价）：出 `pairs_1500_*.jsonl` 时按**源帧**质心 x 重排 A/B（需换位 3,014/6,600 = 45.7%），
删掉注入模板里那句左右断言，把逐对几何事实写进 `SYSTEM_SUFFIX_5IMG`，然后**重跑重写**
（正文的肢体描述是照着当时那张骨架写的，只换位不换文本会把描述张冠李戴）；
134 条两帧左右互换的对子在任何"左侧人"式表述下都会错，建议按身份词改写或直接剔除。
重跑前先把本次的三量法判定与断言抽取固化成 `assemble` 之后的门禁。
