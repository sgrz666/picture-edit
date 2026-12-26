# SalArt-VQA 缺陷检测与 agy 主动观察对照（2026-12-26）

## 1. 实验目的

仅使用本机已登录的 `agy` 订阅（`gemini-helium-high`，零付费 API Key），在冻结版 `salartvqa/SalArt-VQA` v1 上对照三组视觉观察策略，验证模型自主逐步查看两个局部窗口能否提升生成缺陷二分类（Q1）的平衡准确率：

- `A_只看整图`：只读原图 1 次后直接作答（模拟单图问答）。
- `B_固定选区`：先读原图，再按固定种子（`20261226`，与图内容无关）依次读 2 个预设无损局部窗口后作答。
- `C_自主选区`：先读原图，自主选第 1 个窗口并等待返回，再自主选第 2 个不同窗口并等待返回后作答。

当前仅完成**环境搭建、数据集冻结与分层、离线计分与事件审计自测、以及 16 张图片三组 Pilot（48 个独立串行会话）**；未扩大至正式首批（100 图）或全量实验，试跑样本封存待复核。

## 2. 里面有什么

- `scripts/common.py`：冻结版本号、种子 `20261226`、SHA256、路径/会话脱敏，以及与官方 `SalArt-VQA/metrics.py` 一致的 `parse_official_response` / `normalize_answer`。
- `scripts/crops.py`：无损 9 窗口裁图（统一向下取整 `cw = W//2, ch = H//2`，左上角 `0%/25%/50%`，行序 1–9，逐像素校验）及 Arm B 固定窗口/执行顺序确定性抽样。
- `scripts/prompts.py`：A/B/C 三组题面组装，原文保留官方 `system_prompt` 和 `q1_prompt`，B/C 共享相同 9 窗口坐标说明，屏蔽分组名、标签与数据集名。
- `scripts/prepare_dataset.py`：下载并按 `release.json` 校验 5 个 parquet 分片 SHA256，生成 950 图匿名映射与严格无重叠分层清单（Pilot 16 / 正式首批 100 / 正式余量 715 / 配对 Q4 119 对），本地导出 Pilot 无损原图与 9 窗口（`data/pilot_images/`，已 gitignore）。
- `scripts/validator.py`：`stream-json` 工具事件审计器，核验模型、单会话、工具白名单、路径隔离、精确读图数与顺序、以及严格逐步读图（相邻两次 `read_file` 间必须有已完成的 `agent_response` 且无并行请求）。
- `scripts/runner.py`：串行隔离执行器（每题独立仓库外临时目录 + 精确文件白名单 `settings.json` + 清空全部 `*_API_KEY`/`SECRET`/`TOKEN` 环境变量），遇越权立刻中止、遇 C 组非逐步读图立刻暂停，记录批前后 `agy usage`。
- `scripts/scoring.py`：离线 Q1/Q4 计分、10,000 次分层配对 Bootstrap（`C−A` / `C−B` / `B−A`）与翻转错例汇总。
- `scripts/build_review_materials.py`：生成三组完整样例和 Pilot 验收报告。
- `tests/test_salart_protocol.py`：7 项离线单测，覆盖无损裁图、题面一致与防泄露、少读/多读/重复读/并行读/越权/无效 JSON 拦截、无效答案计错、真实图误报率口径及 Q4 配对计分。
- `data/dataset_freeze.json`、`data/split_manifest_public.json`：公开冻结指纹与无标签分层清单；`data/private/answer_map.json` 为仅评分端使用的私有标签映射（执行器不读取）。
- `output/pilot_predictions.jsonl`、`output/pilot_run_metadata.json`、`output/pilot_metrics.json`：48 条逐题记录、批前后额度与版本指纹、离线汇总指标。
- `logs/events/pilot_*.jsonl`：48 份脱敏后的完整工具调用事件日志。
- `report/pre_pilot_review_samples.json`、`report/post_pilot_arm_examples.json`、`report/pilot_review_report.md`：试跑前隔离目录/完整三组题面/权限配置样例、试跑后三组完整事件样例及验收报告。

复现离线校验与计分命令：

```powershell
python -m pytest experiments/SalArt-VQA缺陷检测与agy主动观察对照-20261226/tests/test_salart_protocol.py -v
python experiments/SalArt-VQA缺陷检测与agy主动观察对照-20261226/scripts/scoring.py
```

## 3. 关键结论（16 图 Pilot 验收结果，不作正式实验结论）

- **数据与运行合规**：`salartvqa/SalArt-VQA` v1（`f4e90e49f0ca033c5191c210735d8d3e53eed948`）5 个分片 SHA256 全匹配；Pilot 含 8 张非配对缺陷图（覆盖 5 类命名缺陷：`anatomy_anomaly` 3、`topology_anomaly` 2、`count_anomaly` 1、`local_render_structure_anomaly` 1、`plausibility_anomaly` 1）+ 8 张真实参考图，与 119 对配对样本 0 重叠。`agy 1.6.4`（SHA256 `a96005a6...`）串行完成 **48/48** 会话，独立会话唯一性 **48/48**，有效格式率 **48/48 (100%)**，严格逐步读图通过率 **48/48 (100%)**（C 组 16/16 均在首个局部返回后再选第 2 个窗口，无并行读图、无越权、无暂停）。
- **Pilot Q1 指标（正=8，负=8）**：
  - `A_只看整图`：平衡准确率 **87.50%**，缺陷召回 **75.00% (6/8)**，真实图误报 **0.00% (0/8)**，无效 0/16，耗时中位数 **24.63s**（P95 66.86s），平均 `total_tokens` 21,657。
  - `B_固定选区`：平衡准确率 **93.75%**，缺陷召回 **87.50% (7/8)**，真实图误报 **0.00% (0/8)**，无效 0/16，耗时中位数 **23.03s**（P95 75.50s），平均 `total_tokens` 29,641。
  - `C_自主选区`：平衡准确率 **87.50%**，缺陷召回 **87.50% (7/8)**，真实图误报 **12.50% (1/8)**，无效 0/16，耗时中位数 **28.94s**（P95 54.20s），平均 `total_tokens` 34,805。
- **翻转与配对 Bootstrap（10,000 次）**：`C − A` 平衡准确率差值 `+0.0000`（95% CI `[-0.1250, +0.1875]`），其中 A 错 C 对 1 张（`S0442`，`anatomy_anomaly`，C 选窗口 `[6, 7]`，B 用 `[3, 7]` 也答对），A 对 C 错 1 张（`S0381`，真实图误报，C 选窗口 `[9, 7]`，A/B 均答对）；`C − B` 差值 `-0.0625`（95% CI `[-0.1875, +0.0000]`）；`B − A` 差值 `+0.0625`（95% CI `[+0.0000, +0.1875]`）。小样本区间均跨零，仅作流程验收。
- **耗时与订阅额度**：48 会话串行总耗时 **30m 27s**（均约 37.9s/会话）。`agy usage` 批前→批后 Gemini 周剩余额度 **60% → 56%（−4%）**、5 小时窗剩余额度 **56% → 40%（−16%）**（因与本对话共用同一订阅且显示精度为 1%，无法精确单因归属；按此上界估算，正式首批 100 图 / 300 会话约需 ~3.2 小时、跨 1–2 个 5 小时窗口及约 ~25% 周额度，正式全量需跨周分批）。

## 4. 与其他实验的关系

- 上游方案与复核标准：[`docs/SalArt-VQA缺陷检测与agy主动观察对照方案.md`](../../docs/SalArt-VQA缺陷检测与agy主动观察对照方案.md)。
- 隔离权限与工具事件审计设计借鉴项目内 `src/pose_control/qwen21_semantic_rl/judge/group_reward/{cli_runner.py,event_validator.py}`，本实验为纯独立离线评测，不改动训练源码与既有实验产物。
- 当前停留在 Pilot 验收节点，等待复核确认后再决定是否启用正式首批（`data/split_manifest_public.json` 中的 `formal_batch1_anon_ids`，100 张未调试图片）。
