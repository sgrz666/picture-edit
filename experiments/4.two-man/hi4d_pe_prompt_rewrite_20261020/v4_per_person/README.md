# v4_per_person — 逐人单骨架重写（Hi4D Plan A v4）

## 目的

修 v3 的“人物动作张冠李戴”：v3 的顺序门只保证 `<image3>` 喂的是源图左侧那人，
不保证正文描述的是这个人。逐图复核在 72 面板抓到 10 例、48 面板抓到 2 例
（两例全在 `is_crossed`），形态是“把 A 的肢体写到 B 名下”和“照抄源图动作”。

v4 把输入拆到最小：每次只喂**一个人的目标骨架**，并附一张由**同一组关键点**量出的事实表；
人物 1/2 由代码按 `left_actor` 拼装；互动（左右换位、接触、哪只手到哪个部位）全部由关键点计算，
不再让语言模型决定谁是谁。

坐标前提（实测）：`processed_512_1500/.../{A,B}_npy` 是 **SMPL-24**（24×4，x/y/conf/1），
不是 DWPose-18。按旧索引读肩宽只有 6–12 px；按 SMPL-24 读，肩 16/17、肘 18/19、腕 20/21、
踝 7/8，与骨架 PNG 的白色像素 bbox 一致。

## 里面有什么

- `person_cache/{split}/<target>__{A,B}.json`：3,000 条逐人记录（1,500 目标 × 2 人）。
  每条的 `clauses` 是最终入句的五段（torso / head / arm_higher / arm_lower / legs），
  `facts` 是测量值，`attempts` 是模型原文，`problems` 与 `fallback_fields` 记录被替换的字段。
- `annotated/{split}/`：喂给重写模型的单骨架图，腕部标 A1（画面较高）/ A2（较低）。
- `prompts/hi4d_{split}_prompts_v2.jsonl`：最终库，6,558 行，schema `hi4d_pei2i_q4_plan_a_v4`
  （train 5,358 / val 600 / test 600；42 条 train `side_ambiguous` 被剔除而不是猜顺序）。
- `records/{split}/`：逐 pair 的最终记录，含 `interaction` 与 `per_person`（身份、五段、来源 cache sha）。
- `report/FINAL_20261029.json`：总判定。当前 `VERDICT = READY`，`failures = []`。
- `report/gate_v4/`、`report/contamination_v4/`：顺序门与污染扫描的逐条/汇总证据。
- `qc/`：抽查面板（源图、目标 GT、合并骨架、两人单骨架 + 正文）。

## 怎么跑

    PY=/home/shangguanrz/miniconda3/envs/deepgen/bin/python
    S=experiments/"4.two-man"/hi4d_pe_prompt_rewrite_20261020/scripts/pe_rewrite_hi4d_per_person_v4.py
    $PY "$S" facts --ids <pair_id>              # 只读测量
    $PY "$S" describe --sample 12 --seed 7      # 小样本重写
    $PY "$S" describe                           # 全量 1,500 目标 / 3,000 次
    $PY "$S" assemble                           # 拼 6,558 行
    $PY "$S" qc --ids <pair_id,...>             # 出复核面板

三个 PE 服务（18791–18793）已在运行时直接复用；`describe` 不启动/不杀别人的服务。

## 关键数字（2026-10-29）

- 逐人调用：3,000 次，2,992 ok、8 条字段级问题（0.27%）、0 失败、0 全模板回退。
  8 条全部是“头部写了 2D 关键点支撑不了的转动”，该字段已用测量模板替换。
- 顺序门：6,558 行，`NEW_order_failures = 0`、`colour_contract_records = 0`、
  `coverage_shortfall = 0`；`OLD_order_failures = 2,972`（同一批 `left_actor=B`）。
- 污染扫描：像素数值、颜色骨架、元指令、硬否定、精确距离、交叉句全部 0。
- 文本长度 287–347 词（中位 308）。比 v3 更长，因为逐人两臂/躯干/腿都写全。
  模型自由发挥的 `weight shifted/carried` 一类无测量依据措辞在装配时清除，最终 **0 条**。
- 测试 `tests/test_hi4d_per_person_rewrite.py` **12 passed**（含 SMPL-24、left_actor 归属、
  越肩余量正反例、数字清洗、方向/腿型冲突、体重措辞清洗）。
- 接触事实分布：hand_to_part 3,747 / separated 1,457 / body_to_body 899 / near 455；
  全部以“In the target skeletons,”限定，是骨架空间的陈述，不是 3D 物理断言。
- “crossed/across”这个说法单独复核：1,831 条唯一手臂子句声称交叉，
  其中 1,192 条（65.1%）在肩轴投影上没有越过对侧肩（余量 <0.2 肩宽），
  装配时替换为测量模板；639 条保留。行级 repair 计数 4,045 是被目标帧复用放大的，别当比例。

## 与其他版本的关系

- v3/v2 库原样保留（`v3_plan_a/`、`prompts/`），v4 不覆盖它们。
- `scripts/data/prepare_qwen21_fixedpair_v5.py` 已由 `scripts/switch_to_v4_bank.py
  --apply --confirm-switch` 指向 v4（schema pin `_v4`）；两对固定 pair 通过 sha、顺序与文本门。
- **没有**重跑训练或出图。换库后要新建带日期的 pilot 根；别在现役 pilot 里跑 `lock()`
  （它会写 `data/selection.json` 到硬编码的 HROOT）。

## 边界

- 关键点只有 24 个 SMPL 关节，没有手/脸；接触与方向都是 2D 投影事实。
- 校验能抓：人物归属、腕高、肘弯、伸展/贴身、躯干与头方向、腿型、数字/颜色/元指令。
  抓不住：Hi4D 跟踪本身标错人；那需要外观级证据。
- 本目录只证明“文本与目标骨架一致”，不等于出图效果；出图评测是下一步。
