# SalArt-VQA 16 图三组 Pilot 验收报告

> **重要声明**：本报告仅覆盖 16 张试跑图片（48 个独立 `agy` 会话，每图 3 组），按方案用于流程、隔离、逐步选区、耗时与订阅消耗验证，**不扩大至正式实验**；试跑样本后续封存，不计入正式 815 图主结论。

## 1. 运行环境与冻结指纹

- **数据集**：`salartvqa/SalArt-VQA` (`v1`, frozen revision `f4e90e49f0ca033c5191c210735d8d3e53eed948`)
- **5 个 Parquet 分片 SHA256**：全部与 `release.json` 一致（全 950 行汇总摘要 `9f085f81b7bbb72c...`）
- **模型与 CLI**：`gemini-helium-high`，`agy 1.6.4` (`SHA256: a96005a611213c9136a0d54c3b842076c2ee93ee7fd40455e24bd84da1203018`)
- **运行配置哈希**：`c2cad5b5086c92827a7f371b80402177e3a39a6af56364794378643e7edd566e`
- **官方 Q1 提示词哈希**：`system_prompt=e2d85fb645ad696b...`，`q1_prompt=3681cbd00624339d...`
- **运行状态**：`COMPLETED`（完成 48/48 会话，独立会话唯一性：`True`）
- **批前订阅额度**：Gemini Models | Weekly Limit Remaining | 60% | 2026-12-31T03:08:30Z；Gemini Models | Five Hour Limit Remaining | 56% | 2026-12-26T07:46:11Z
- **批后订阅额度**：Gemini Models | Weekly Limit Remaining | 56% | 2026-12-31T03:08:30Z；Gemini Models | Five Hour Limit Remaining | 40% | 2026-12-26T07:46:11Z
- **额度归因说明**：本轮与当前对话会话共用同一 Gemini 订阅额度且 `agy usage` 仅以 1% 步进显示，故无法将百分比变动精确单因归属至 48 次试跑调用。

## 2. 读图合规与逐步选区审计

| 组别 | 样本数 | 有效记录 | 严格逐步读图通过 | 独立会话数 | 耗时中位数 (s) | 耗时 P95 (s) | 平均 total_tokens | 平均 cache_read_tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A_只看整图 | 16 | 16/16 | 16/16 | 16 | 24.625 | 66.864 | 21656.62 | 36430.06 |
| B_固定选区 | 16 | 16/16 | 16/16 | 16 | 23.031 | 75.497 | 29640.88 | 89577.94 |
| C_自主选区 | 16 | 16/16 | 16/16 | 16 | 28.938 | 54.202 | 34805.44 | 87449.12 |

## 3. Pilot Q1 量化结果（仅作流程验收，不作正式结论）

| 组别 | 平衡准确率 (主指标) | 普通准确率 | 缺陷召回率 (正=8) | 真实图答对率 (负=8) | 真实图误报率 (明确答 yes) | 无效数/总数 |
|---|---:|---:|---:|---:|---:|---:|
| A_只看整图 | **87.50%** | 87.50% | 75.00% (6/8) | 100.00% (8/8) | 0.00% (0/8) | 0/16 |
| B_固定选区 | **93.75%** | 93.75% | 87.50% (7/8) | 100.00% (8/8) | 0.00% (0/8) | 0/16 |
| C_自主选区 | **87.50%** | 87.50% | 87.50% (7/8) | 87.50% (7/8) | 12.50% (1/8) | 0/16 |

### 配对 Bootstrap（10,000 次分层重采样，seed=20261226）

| 对比 | 平衡准确率差值 | 95% CI | 缺陷召回率差值 (95% CI) | 真实图误报率差值 (95% CI) |
|---|---:|---|---:|---:|
| C − A | +0.0000 | [-0.1250, +0.1875] | +0.1250 ([+0.0000, +0.3750]) | +0.1250 ([+0.0000, +0.3750]) |
| C − B | -0.0625 | [-0.1875, +0.0000] | +0.0000 ([+0.0000, +0.0000]) | +0.1250 ([+0.0000, +0.3750]) |
| B − A | +0.0625 | [+0.0000, +0.1875] | +0.1250 ([+0.0000, +0.3750]) | +0.0000 ([+0.0000, +0.0000]) |

## 4. A vs C 翻转案例与错例索引

- **A 错 C 对**：1 张
- **A 对 C 错**：1 张

### A 错 C 对明细

| 匿名图号 | 角色 | 缺陷类型 | 金标 | A 预测 | C 预测 | C 观察窗口 | B 是否答对 (窗口) |
|---|---|---|---|---|---|---|---|
| S0442 | artifact | anatomy_anomaly | yes | no | yes | [6, 7] | True ([3, 7]) |

### A 对 C 错明细

| 匿名图号 | 角色 | 缺陷类型 | 金标 | A 预测 | C 预测 | C 观察窗口 | B 是否答对 (窗口) |
|---|---|---|---|---|---|---|---|
| S0381 | clean_reference | NA | no | no | yes | [9, 7] | True ([2, 9]) |

## 5. 逐图三组对齐明细（16 张）

| 匿名图号 | 角色 | 缺陷类型 | 金标 | A (预测/对) | B (预测/对/窗口) | C (预测/对/窗口) |
|---|---|---|---|---|---|---|
| S0869 | clean_reference | NA | no | no / ✓ | no / ✓ / [2, 5] | no / ✓ / [6, 9] |
| S0587 | artifact | topology_anomaly | yes | yes / ✓ | yes / ✓ / [3, 8] | yes / ✓ / [2, 8] |
| S0287 | clean_reference | NA | no | no / ✓ | no / ✓ / [1, 2] | no / ✓ / [7, 5] |
| S0216 | artifact | count_anomaly | yes | yes / ✓ | yes / ✓ / [9, 8] | yes / ✓ / [8, 5] |
| S0539 | artifact | topology_anomaly | yes | yes / ✓ | yes / ✓ / [4, 1] | yes / ✓ / [5, 2] |
| S0258 | clean_reference | NA | no | no / ✓ | no / ✓ / [5, 1] | no / ✓ / [4, 8] |
| S0711 | artifact | anatomy_anomaly | yes | yes / ✓ | yes / ✓ / [2, 4] | yes / ✓ / [4, 6] |
| S0355 | artifact | plausibility_anomaly | yes | yes / ✓ | yes / ✓ / [9, 3] | yes / ✓ / [4, 6] |
| S0448 | artifact | anatomy_anomaly | yes | no / ✗ | no / ✗ / [3, 2] | no / ✗ / [1, 2] |
| S0747 | clean_reference | NA | no | no / ✓ | no / ✓ / [4, 2] | no / ✓ / [2, 5] |
| S0179 | clean_reference | NA | no | no / ✓ | no / ✓ / [7, 8] | no / ✓ / [1, 6] |
| S0381 | clean_reference | NA | no | no / ✓ | no / ✓ / [2, 9] | yes / ✗ / [9, 7] |
| S0248 | artifact | local_render_structure_anomaly | yes | yes / ✓ | yes / ✓ / [3, 1] | yes / ✓ / [9, 1] |
| S0442 | artifact | anatomy_anomaly | yes | no / ✗ | yes / ✓ / [3, 7] | yes / ✓ / [6, 7] |
| S0731 | clean_reference | NA | no | no / ✓ | no / ✓ / [2, 8] | no / ✓ / [5, 7] |
| S0220 | clean_reference | NA | no | no / ✓ | no / ✓ / [9, 3] | no / ✓ / [5, 6] |

## 6. 交付验收材料索引

- 数据冻结与分层清单：`data/dataset_freeze.json`、`data/split_manifest_public.json`、`data/private/answer_map.json`（仅评分端）
- 试跑前复核样例（隔离目录、完整三组题面、权限配置）：`report/pre_pilot_review_samples.json`
- 48 条逐题记录：`output/pilot_predictions.jsonl`
- 批前后额度、版本与哈希：`output/pilot_run_metadata.json`
- 48 份脱敏工具事件日志：`logs/events/pilot_*.jsonl`
- 三组完整样例（含原始脱敏事件）：`report/post_pilot_arm_examples.json`
- 量化与 Bootstrap 汇总：`output/pilot_metrics.json`
- 离线计分与事件审计自测：`tests/test_salart_protocol.py`
