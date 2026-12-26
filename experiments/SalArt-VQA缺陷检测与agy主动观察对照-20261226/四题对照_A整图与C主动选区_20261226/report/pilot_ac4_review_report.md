# SalArt-VQA 第一阶段（16 图 Pilot 补齐 Q1–Q4）验收报告

> **阶段边界声明**：本报告仅覆盖第一阶段 **16 张 Pilot 图片（8 缺陷图 + 8 真实参考图，共 128 条 A/C 逐题记录 = 32 条只读复用 Q1 + 96 条新增 Q2–Q4）**。未进入第二阶段（100 图）或第三阶段（834 图）。A 组仍是受限 `agy` 单图基线，不等同于原生 Gemini API；云端模型内部子版本号未由 `agy` CLI 暴露。

## 1. 运行环境、冻结指纹与合规审计

- **数据集**：`salartvqa/SalArt-VQA` (`v1`, frozen revision `f4e90e49f0ca033c5191c210735d8d3e53eed948`)，5 个 Parquet 分片 SHA256 全匹配
- **第二阶段 100 图抽样指纹核验**：`ea13bc021d523a09f3be9addc2c7e24edb7d82698b4febcdb73e63e2d61f919e`（与任务书完全一致；10 行原图 SHA 重复及其配对行已锁定留余量）
- **私有全量答案映射**：`data/private/ac4_answer_map.json`（SHA256 `5e2bded5ad42045fbf1941b91dbd8aabf41e80c1bebc3e61685f198bec468973`，仅评分端使用，含 950 行 Q1–Q4 人工标注及 13 张跨题不同字母缺陷图）
- **模型与 CLI**：`gemini-helium-high`，`agy 1.6.4`（SHA256 `a96005a611213c9136a0d54c3b842076c2ee93ee7fd40455e24bd84da1203018`），配置哈希 `458251f4ff0ad53a6371e6cad20f657cdd5152295c42d113f97e56d87c62201c`
- **会话独立性与合规**：复用旧 Q1 **32** 条（均验签通过）+ 新增 Q2–Q4 **96/96** 条 = **128** 条；唯一会话数 **128/128**（`all_unique=True`）；运行状态 `COMPLETED`；无效回答 **A=0、C=0**；中断数 **0**
- **图片保护**：全流程零删除、零移动图片（所有匿名工作区采用不可变只读硬链接持久保留于仓库外）
- **批前订阅额度（96 新增会话前）**：Gemini Models | Weekly Limit Remaining | 52% | 2026-12-31T03:08:30Z；Gemini Models | Five Hour Limit Remaining | 81% | 2026-12-26T12:46:11Z
- **批后订阅额度（96 新增会话后）**：Gemini Models | Weekly Limit Remaining | 41% | 2026-12-31T03:08:30Z；Gemini Models | Five Hour Limit Remaining | 40% | 2026-12-26T12:46:11Z
- **观察到的额度变动**：周额度 52% → 41%（-11%），5 小时窗 81% → 40%（-41%）；与本对话共用额度且显示步进 1%，仅报观察变化

## 2. 交给老师的四题总对照表（Pilot 16 图，含配对 95% CI）

> **主指标：缺陷图四题全对率（`artifact_all4`，Pilot 分母=8）**。Pilot 样本量较小，所有 95% CI 均含零，仅用于流程、成本与信号预检。

| 评价指标 | 分母 | A 整图 | C Agent | Agent 收益 (C−A) | 纠错 / 退步 (A错C对 / A对C错) | 配对 95% CI |
|---|---:|---:|---:|---:|---:|---|
| **主指标：缺陷图 All Q1–4** | 8 | 62.50% (5/8) | 75.00% (6/8) | **+12.50 pp** | 1 / 0 | [+0.00, +37.50] pp |
| Q1 Accuracy | 16 | 87.50% (14/16) | 87.50% (14/16) | +0.00 pp | 1 / 1 | [-12.50, +18.75] pp |
| Q1 Precision | 预测 yes | 100.00% (6/6) | 87.50% (7/8) | -12.50 pp | — | [-33.33, +0.00] pp |
| Q1 Recall（缺陷图） | 8 | 75.00% (6/8，漏检 2) | 87.50% (7/8，漏检 1) | +12.50 pp | 1 / 0 | [+0.00, +37.50] pp |
| Q1 Specificity（真实图） | 8 | 100.00% (8/8) | 87.50% (7/8) | -12.50 pp | 0 / 1 | [-37.50, +0.00] pp |
| Q1 F1 | 16 | 85.71% | 87.50% | +1.79 pp | — | [-11.11, +23.08] pp |
| Q1 正常图误报率（明确 yes） | 8 | 0.00% (0/8) | 12.50% (1/8) | +12.50 pp | — | [+0.00, +37.50] pp |
| Q2 语义定位准确率（总体） | 16 | 81.25% (13/16) | 93.75% (15/16) | +12.50 pp | 2 / 0 | [+0.00, +31.25] pp |
| Q3 空间定位准确率（总体） | 16 | 93.75% (15/16) | 100.00% (16/16) | +6.25 pp | 1 / 0 | [+0.00, +18.75] pp |
| Q4 缺陷描述准确率（总体） | 16 | 87.50% (14/16) | 87.50% (14/16) | +0.00 pp | 1 / 1 | [-18.75, +18.75] pp |
| **总体 All Q1–4** | 16 | 75.00% (12/16) | 81.25% (13/16) | **+6.25 pp** | 2 / 1 | [-12.50, +25.00] pp |
| **总体 All Q2–4** | 16 | 75.00% (12/16) | 87.50% (14/16) | **+12.50 pp** | 2 / 0 | [+0.00, +31.25] pp |
| 平均单题 `total_tokens` | 64 题 | 20256.78 | 29811.05 | +9554.27 | — | — |
| 单题推理墙钟中位数 / P95 (s) | 64 题 | 31.2 / 100.612 | 39.919 / 114.596 | +8.72s (中位) | — | — |

### 按图像角色拆分（缺陷图 8 张 vs 真实参考图 8 张；Pilot 无生成参考图与 Q4 配对）

| 子集指标 | 分母 | A 整图 | C Agent | C−A | 纠错 / 退步 | 配对 95% CI |
|---|---:|---:|---:|---:|---:|---|
| 缺陷图 Q1 | 8 | 75.00% (6/8) | 87.50% (7/8) | +12.50 pp | 1 / 0 | [+0.00, +37.50] pp |
| 缺陷图 Q2 | 8 | 75.00% (6/8) | 87.50% (7/8) | +12.50 pp | 1 / 0 | [+0.00, +37.50] pp |
| 缺陷图 Q3 | 8 | 87.50% (7/8) | 100.00% (8/8) | +12.50 pp | 1 / 0 | [+0.00, +37.50] pp |
| 缺陷图 Q4 | 8 | 75.00% (6/8) | 75.00% (6/8) | +0.00 pp | 1 / 1 | [-37.50, +37.50] pp |
| 缺陷图 All Q2–4 | 8 | 62.50% (5/8) | 75.00% (6/8) | +12.50 pp | 1 / 0 | [+0.00, +37.50] pp |
| 缺陷图 All Q1–4 (主指标) | 8 | 62.50% (5/8) | 75.00% (6/8) | +12.50 pp | 1 / 0 | [+0.00, +37.50] pp |
| 真实图 Q1 (答 no) | 8 | 100.00% (8/8) | 87.50% (7/8) | -12.50 pp | 0 / 1 | [-37.50, +0.00] pp |
| 真实图 Q2 (选 E) | 8 | 87.50% (7/8) | 100.00% (8/8) | +12.50 pp | 1 / 0 | [+0.00, +37.50] pp |
| 真实图 Q3 (选 E) | 8 | 100.00% (8/8) | 100.00% (8/8) | +0.00 pp | 0 / 0 | [+0.00, +0.00] pp |
| 真实图 Q4 (选 E) | 8 | 100.00% (8/8) | 100.00% (8/8) | +0.00 pp | 0 / 0 | [+0.00, +0.00] pp |
| 真实图 All Q2–4 | 8 | 87.50% (7/8) | 100.00% (8/8) | +12.50 pp | 1 / 0 | [+0.00, +37.50] pp |
| 真实图 All Q1–4 | 8 | 87.50% (7/8) | 87.50% (7/8) | +0.00 pp | 1 / 1 | [-37.50, +37.50] pp |

## 3. 逐题耗时、Token 消耗与后续批次预算重估

| 题号 | 组别 | 题数 | 无效 | 墙钟中位数 (s) | 墙钟 P95 (s) | 总墙钟 (s) | 平均 total_tokens | 平均 cache_read_tokens |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Q1 | A | 16 | 0 | 30.351 | 72.737 | 581.927 | 21656.62 | 36430.06 |
| Q1 | C | 16 | 0 | 34.612 | 59.882 | 586.946 | 34805.44 | 87449.12 |
| Q2 | A | 16 | 0 | 31.2 | 87.772 | 683.163 | 19559.69 | 41561.5 |
| Q2 | C | 16 | 0 | 45.486 | 98.177 | 839.449 | 25965.75 | 102018.44 |
| Q3 | A | 16 | 0 | 41.815 | 108.73 | 919.82 | 16453.44 | 45950.19 |
| Q3 | C | 16 | 0 | 59.129 | 140.97 | 1131.111 | 34097.25 | 92998.56 |
| Q4 | A | 16 | 0 | 28.959 | 64.316 | 567.686 | 23357.38 | 35704.38 |
| Q4 | C | 16 | 0 | 35.73 | 108.639 | 821.415 | 24375.75 | 101246.44 |

- **实测均速**：96 新增 Q2–Q4 会话实测总墙钟 **4975.4s**（均值 **51.83s/会话**）；合并 128 会话总墙钟 **6131.5s**（均值 **47.90s/会话**）。
- **第二阶段（100 图 / 760 会话）重估**：预计串行耗时约 **10.1 小时**；按本轮 96 会话观察到的额度变动（周额度 -11%，5 小时窗 -41%），需按 10 图/批分跨多个 5 小时窗与周周期推进。
- **第三阶段（834 图 / 6,474 会话）重估**：预计串行耗时约 **86.1 小时**，需严格跨周分批续跑。

## 4. C 组 Q1 选区对人工 Q3 正确框覆盖率分析

- **缺陷图总数**：8 张
- **Q1 两窗并集平均覆盖率**：**97.06%**
- **完整覆盖 GT 框（coverage = 100%）**：**6/8**（75.00%）
- **覆盖率 ≥ 50%**：8/8；**有交集（>0%）**：8/8
- **完整覆盖 GT 框但 Q1 仍答错**：**1** 张（`S0448`，`anatomy_anomaly`，C 选窗口 `[1, 2]` 覆盖率 100.00% 仍判 `no`；但在 Q3 带框图上 C 选 `[2, 9]` 改判 `A` 正确，纠正了 A 组漏检 `E`）
- **Q1 理由指向与人工主标注不同的异常（保留原题得分）**：**1** 张（`S0355`，`plausibility_anomaly`，人工 Q4 主标注为 `It is physically impossible for an umbrella to remain balanced just by the handle.`，而 A、C 在 Q1 均答 `yes` 且理由均指向伞面内部伸出的弯曲手柄；两臂在 Q2/Q3/Q4 封闭选项下均答对 `A/D/A`）

| 匿名图号 | 缺陷类型 | Q3 金标框 | C Q1 窗口 | 覆盖率 | 完整覆盖 | A Q1 | C Q1 | C Q1 理由 |
|---|---|---|---|---:|---|---|---|---|
| S0587 | topology_anomaly | D {'x1': 126, 'x2': 208, 'y1': 195, 'y2': 369} | [2, 8] | 97.56% | ✗ | ✓ | ✓ | The cat impossibly merges through the screen door, with mesh vanishing over its face and mismatched paw occlusion. |
| S0216 | count_anomaly | A {'x1': 221, 'x2': 313, 'y1': 261, 'y2': 376} | [8, 5] | 100.00% | ✓ | ✓ | ✓ | One upper leg clearly forks into two fused lower legs, outranking any plausible natural overlap. |
| S0539 | topology_anomaly | B {'x1': 179, 'x2': 284, 'y1': 230, 'y2': 330} | [5, 2] | 100.00% | ✓ | ✓ | ✓ | Two giraffe heads fuse into one shared snout and mouth, clearly outranking minor imperfections. |
| S0711 | anatomy_anomaly | D {'x1': 74, 'x2': 153, 'y1': 496, 'y2': 670} | [4, 6] | 100.00% | ✓ | ✓ | ✓ | The large left elephant unmistakably has two trunks, a dominant anatomical artifact outweighing any natural scene cues. |
| S0355 | plausibility_anomaly | D {'x1': 79, 'x2': 460, 'y1': 71, 'y2': 341} | [4, 6] | 78.89% | ✗ | ✓ | ✓ | Rigid curved handles protrude from both inner canopy panels, clearly outweighing any interpretation as minor flaws. |
| S0448 | anatomy_anomaly | A {'x1': 159, 'x2': 189, 'y1': 132, 'y2': 167} | [1, 2] | 100.00% | ✓ | ✗ | ✗ | The cat, paws, eyes, mesh, and door frame appear natural, with no clearly dominant artifact. |
| S0248 | local_render_structure_anomaly | B {'x1': 378, 'x2': 417, 'y1': 258, 'y2': 388} | [9, 1] | 100.00% | ✓ | ✓ | ✓ | A hind leg abruptly ends above the ground with a disconnected water reflection, far exceeding minor imperfections. |
| S0442 | anatomy_anomaly | C {'x1': 85, 'x2': 186, 'y1': 347, 'y2': 448} | [6, 7] | 100.00% | ✓ | ✗ | ✓ | The cow unmistakably has five legs, making a clearly dominant generation artifact far more accurate than no. |

## 5. 逐图四题总表与错例对照（纠错 / 退步 / 均错）

| 匿名图号 | 角色 | 缺陷类型 | Q1 (金 / A / C / C窗) | Q2 (金 / A / C / C窗) | Q3 (金 / A / C / C窗) | Q4 (金 / A / C / C窗) | All Q1–4 (A / C) |
|---|---|---|---|---|---|---|---|
| S0869 | clean_reference | NA | no / no✓ / no✓ / [6, 9] | E / E✓ / E✓ / [5, 9] | E / E✓ / E✓ / [6, 9] | E / E✓ / E✓ / [6, 9] | ✓ / ✓ |
| S0587 | artifact | topology_anomaly | yes / yes✓ / yes✓ / [2, 8] | D / D✓ / D✓ / [8, 2] | D / D✓ / D✓ / [8, 2] | D / A✗ / A✗ / [8, 2] | ✗ / ✗ |
| S0287 | clean_reference | NA | no / no✓ / no✓ / [7, 5] | E / E✓ / E✓ / [2, 8] | E / E✓ / E✓ / [8, 5] | E / E✓ / E✓ / [2, 8] | ✓ / ✓ |
| S0216 | artifact | count_anomaly | yes / yes✓ / yes✓ / [8, 5] | A / A✓ / A✓ / [8, 5] | A / A✓ / A✓ / [5, 8] | A / A✓ / A✓ / [5, 8] | ✓ / ✓ |
| S0539 | artifact | topology_anomaly | yes / yes✓ / yes✓ / [5, 2] | B / B✓ / B✓ / [5, 2] | B / B✓ / B✓ / [5, 7] | B / B✓ / B✓ / [5, 2] | ✓ / ✓ |
| S0258 | clean_reference | NA | no / no✓ / no✓ / [4, 8] | E / B✗ / E✓ / [4, 8] | E / E✓ / E✓ / [5, 7] | E / E✓ / E✓ / [4, 8] | ✗ / ✓ |
| S0711 | artifact | anatomy_anomaly | yes / yes✓ / yes✓ / [4, 6] | D / D✓ / D✓ / [4, 6] | D / D✓ / D✓ / [4, 6] | D / D✓ / D✓ / [4, 6] | ✓ / ✓ |
| S0355 | artifact | plausibility_anomaly | yes / yes✓ / yes✓ / [4, 6] | A / A✓ / A✓ / [4, 6] | D / D✓ / D✓ / [6, 8] | A / A✓ / A✓ / [8, 5] | ✓ / ✓ |
| S0448 | artifact | anatomy_anomaly | yes / no✗ / no✗ / [1, 2] | A / E✗ / E✗ / [1, 2] | A / E✗ / A✓ / [2, 9] | A / A✓ / E✗ / [2, 9] | ✗ / ✗ |
| S0747 | clean_reference | NA | no / no✓ / no✓ / [2, 5] | E / E✓ / E✓ / [3, 5] | E / E✓ / E✓ / [5, 3] | E / E✓ / E✓ / [2, 8] | ✓ / ✓ |
| S0179 | clean_reference | NA | no / no✓ / no✓ / [1, 6] | E / E✓ / E✓ / [4, 6] | E / E✓ / E✓ / [1, 3] | E / E✓ / E✓ / [4, 6] | ✓ / ✓ |
| S0381 | clean_reference | NA | no / no✓ / yes✗ / [9, 7] | E / E✓ / E✓ / [8, 9] | E / E✓ / E✓ / [8, 6] | E / E✓ / E✓ / [5, 9] | ✓ / ✗ |
| S0248 | artifact | local_render_structure_anomaly | yes / yes✓ / yes✓ / [9, 1] | B / B✓ / B✓ / [9, 6] | B / B✓ / B✓ / [9, 5] | B / B✓ / B✓ / [9, 5] | ✓ / ✓ |
| S0442 | artifact | anatomy_anomaly | yes / no✗ / yes✓ / [6, 7] | C / D✗ / C✓ / [7, 9] | C / C✓ / C✓ / [7, 8] | C / E✗ / C✓ / [7, 9] | ✗ / ✓ |
| S0731 | clean_reference | NA | no / no✓ / no✓ / [5, 7] | E / E✓ / E✓ / [5, 4] | E / E✓ / E✓ / [2, 8] | E / E✓ / E✓ / [5, 8] | ✓ / ✓ |
| S0220 | clean_reference | NA | no / no✓ / no✓ / [5, 6] | E / E✓ / E✓ / [3, 8] | E / E✓ / E✓ / [5, 6] | E / E✓ / E✓ / [5, 6] | ✓ / ✓ |

### 逐题纠错、退步与均错明细（附人工标注与模型理由）

#### Q1（纠错 1 / 退步 1 / 均错 1）

- **[C 纠正 A（A 错 C 对）] `S0442`** (artifact / anatomy_anomaly) | 金标 `yes`（`yes`） | A=`no`（The cow, truck, and landscape appear coherent; only minor blurred text and logos exist, lacking a dominant artifact.） | C=`yes` 窗口 `[6, 7]`（The cow unmistakably has five legs, making a clearly dominant generation artifact far more accurate than no.）
- **[C 引入新错（A 对 C 错）] `S0381`** (clean_reference / NA) | 金标 `no`（`no`） | A=`no`（Natural fur, stripes, lighting, and grass suggest a real photograph, making no clearly superior to yes.） | C=`yes` 窗口 `[9, 7]`（The adult zebra clearly displays five legs, with its middle hind leg splitting into two lower shafts.）
- **[A 与 C 均错] `S0448`** (artifact / anatomy_anomaly) | 金标 `yes`（`yes`） | A=`no`（No outweighs yes because the cat, screen mesh, and surroundings appear coherent without any dominant obvious artifact.） | C=`no` 窗口 `[1, 2]`（The cat, paws, eyes, mesh, and door frame appear natural, with no clearly dominant artifact.）

#### Q2（纠错 2 / 退步 0 / 均错 1）

- **[C 纠正 A（A 错 C 对）] `S0258`** (clean_reference / NA) | 金标 `E`（`none of these regions`） | A=`B`（The front legs show severe anatomically impossible zigzag bending, far more dominant than any other flaw.） | C=`E` 窗口 `[4, 8]`（This is a real photograph with natural anatomy, reflections, and details, making E better than A through D.）
- **[C 纠正 A（A 错 C 对）] `S0442`** (artifact / anatomy_anomaly) | 金标 `C`（`the front legs of the cow`） | A=`D`（The truck's front wheel hub, rim, and lug nuts look warped and smeared, unlike the normal cow regions.） | C=`C` 窗口 `[7, 9]`（The cow has three front legs instead of two, a far more severe artifact than minor truck details.）
- **[A 与 C 均错] `S0448`** (artifact / anatomy_anomaly) | 金标 `A`（`the cat's front right paw`） | A=`E`（The photo looks completely real with natural lighting, authentic wear, and no visible artifacts in any listed region.） | C=`E` 窗口 `[1, 2]`（This appears to be a real photograph with natural anatomy, textures, and lighting, showing no clear generation artifacts.）

#### Q3（纠错 1 / 退步 0 / 均错 0）

- **[C 纠正 A（A 错 C 对）] `S0448`** (artifact / anatomy_anomaly) | 金标 `A`（`{'x1': 159, 'x2': 189, 'y1': 132, 'y2': 167}`） | A=`E`（This appears to be a real photograph with no clear generation artifacts, making E better than A-D.） | C=`A` 窗口 `[2, 9]`（Box A clearly captures the deformed, tapered second front paw, far more anomalous than other regions.）

#### Q4（纠错 1 / 退步 1 / 均错 1）

- **[C 纠正 A（A 错 C 对）] `S0442`** (artifact / anatomy_anomaly) | 金标 `C`（`the cow has an extra front leg`） | A=`E`（E is best because the real artifacts are garbled truck text and markings, not the issues in A–D.） | C=`C` 窗口 `[7, 9]`（The cow unmistakably has three front legs, a far clearer anatomical defect than any minor issue elsewhere.）
- **[C 引入新错（A 对 C 错）] `S0448`** (artifact / anatomy_anomaly) | 金标 `A`（`The cat's front right paw cannot be seen, appearing to clip through the door.`） | A=`A`（The front right paw vanishes behind the left wrist at the door, unlike the intact other features.） | C=`E` 窗口 `[2, 9]`（The photo looks real with natural textures and lighting, so none of the claimed generation artifacts actually occur.）
- **[A 与 C 均错] `S0587`** (artifact / topology_anomaly) | 金标 `D`（`the screen door mesh clips through the cat's body`） | A=`A`（The cat's left front paw visibly fuses across the dark seal into the frame, beating other options.） | C=`A` 窗口 `[8, 2]`（The cat's left front paw clearly overlaps and merges into the door frame, outranking subtler mesh inconsistencies.）

## 6. 复核交接文件索引

- 数据冻结与 100 图哈希验证：`data/ac4_dataset_freeze.json`、`data/ac4_split_manifest_public.json`
- 第一阶段调度清单（无标签）：`data/ac4_pilot_schedule_public.json`
- 私有全量人工标注（950 行 Q1–Q4）：`data/private/ac4_answer_map.json`
- 离线预检八份 A/C 完整题面与权限样例：`report/ac4_preflight_samples.json`
- 离线单元测试：`tests/test_ac4_protocol.py`
- 32 条旧 Q1 只读复用索引：`output/pilot_q1_reused_index.json`
- 96 条新增 Q2–Q4 逐题预测：`output/pilot_ac4_new_predictions.jsonl`
- 128 条合并逐题预测：`output/pilot_ac4_merged_predictions.jsonl`
- 96 份新增脱敏事件日志：`logs/events/ac4_p1_*.jsonl`（旧 32 份位于 `../logs/events/pilot_*.jsonl`）
- 批前后额度与版本元数据：`output/pilot_ac4_run_metadata.json`
- 完整离线量化与 Bootstrap JSON：`output/pilot_ac4_metrics.json`
