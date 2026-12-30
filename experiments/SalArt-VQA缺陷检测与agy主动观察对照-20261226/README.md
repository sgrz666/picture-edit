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

---

## 5. 阶段更新：整图观察 A 与 Agent 主动选区 C 四题对照（Q1–Q4，2026-12-26）

依据新任务书 [`docs/SalArt-VQA整图与Agent主动观察四题对照任务书.md`](../../docs/SalArt-VQA整图与Agent主动观察四题对照任务书.md)，在独立运行目录 `四题对照_A整图与C主动选区_20261226/` 下完成离线预检及**第一阶段 16 图 Pilot 四题补测**（仅 A/C 两组，只读复用既有 32 条合格 Q1 记录，新增 96 个 Q2–Q4 独立会话，合并 128 条；暂未进入第二阶段 100 图）。

- **合规与零删图**：所有匿名工作区持久化于仓库外只读硬链接目录，全流程零删除/零移动图片；离线单测 `tests/test_ac4_protocol.py` 5/5 通过（连同原 `tests/test_salart_protocol.py` 共 12/12 零警告通过）；第二阶段 100 图抽样 SHA256 `ea13bc021d523a09f3be9addc2c7e24edb7d82698b4febcdb73e63e2d61f919e` 与任务书完全一致；96 新增会话（Q3 严格使用官方 `q3_overlay_image` 及其无损九窗）与 32 复用会话合计 128/128 会话唯一、有效格式率 100%、逐步读图通过率 100%、0 中断。
- **第一阶段 16 图四题结果（8 缺陷图 + 8 真实图；仅流程预检，95% CI 均含零）**：
  - **主指标 缺陷图 All Q1–4**：A **62.50% (5/8)** vs C **75.00% (6/8)**（**+12.50 pp**，纠错 1 / 退步 0，95% CI `[+0.00, +37.50]` pp）。
  - **总体 All Q1–4**：A **75.00% (12/16)** vs C **81.25% (13/16)**（+6.25 pp）；**总体 All Q2–4**：A **75.00% (12/16)** vs C **87.50% (14/16)**（+12.50 pp，纠错 2 / 退步 0）。
  - **逐题总体准确率**：Q1 A 87.50% / C 87.50%（Recall 75.00% → 87.50%，Precision 100.00% → 87.50%，F1 85.71% → 87.50%，正常图误报 0/8 → 1/8）；Q2 A 81.25% / C 93.75%；Q3 A 93.75% / C 100.00%；Q4 A 87.50% / C 87.50%。
  - **C 组 Q1 选区覆盖率**：8 张缺陷图 Q1 两窗并集对人工 Q3 正确框平均覆盖率 **97.06%**，完整覆盖 **6/8 (75.00%)**，其中完整覆盖但 Q1 仍答错 1 张（`S0448`），Q1 理由指向不同异常 1 张（`S0355`，保留原题得分）。
  - **实测耗时与额度重估**：96 新增 Q2–Q4 会话总墙钟 **4,975.4s**（均值 51.83s/会话；合并 128 会话均值 47.90s/会话），批前→批后观察到 Gemini 周剩余额度 **52% → 41%（−11%）**、5 小时窗 **81% → 40%（−41%）**。重估第二阶段 100 图（760 会话）串行约 **10.1 小时**，第三阶段 834 图（6,474 会话）约 **86.1 小时**，均需按批跨周期推进。
- **复核报告与复现命令**：详见 `四题对照_A整图与C主动选区_20261226/report/pilot_ac4_review_report.md`、`report/ac4_preflight_samples.json` 与 `output/pilot_ac4_metrics.json`。

```powershell
python -m pytest experiments/SalArt-VQA缺陷检测与agy主动观察对照-20261226/四题对照_A整图与C主动选区_20261226/tests/test_ac4_protocol.py -v
python experiments/SalArt-VQA缺陷检测与agy主动观察对照-20261226/四题对照_A整图与C主动选区_20261226/scripts/ac4_scoring.py
```

## 6. 人物缺陷专测（已选样，尚未推理）

下一轮 A/C 对照优先使用[人物 100 图清单](四题对照_A整图与C主动选区_20261226/data/human_ac4_100_public.json)。这 100 张与已测的 16 张、原定混合 100 张都不共享原图 SHA256 或非空 `pair_id`。原混合清单和全量分组保留。若以后跑全库，按 ID 核对已测记录，避免重复计分。

本次逐图核对 SalArt-VQA v1 的 950 条记录，按官方 Q2、Q4 正确选项给人物缺陷归类。[候选清单](四题对照_A整图与C主动选区_20261226/data/private/human_review_v1.json)收录 540 条记录，共 537 张不同原图。分类由项目自定，包含只露出手、脚等人体局部的图片。即使画面里有人，官方主要缺陷只涉及动物或物品时也不列入人物缺陷。真实照片选取能辨认人体且 Q2 有相关选项的样本，未穷举远景路人。

| 分组 | 候选记录 | 入选 |
|---|---:|---:|
| 手、手指与腕部 | 205 | 25 |
| 腿脚与下肢交互 | 26 | 7 |
| 手臂与躯干 | 23 | 7 |
| 动作与镜像关系 | 10 | 4 |
| 头部与面部 | 7 | 7 |
| 同场景生成参考 | 119 | 20 |
| 真实照片 | 150 | 30 |

50 张缺陷图中有 20 张带配对参考，其中 17 张涉及手部、2 张涉及头面部、1 张涉及脚。真实照片要求 Q2 至少两个选项提到人体部位，按英文关键词分为含手腕或手部选项 20 张、其余 10 张。抽样时排除重复原图及其配对行，按种子 20261226 在各层内排序。清单按匿名号排序后用 LF 连接，无末尾换行，SHA256 为 `76d749a5ec36fe4c3c66d6dbba71b69f3b133a5708a8c8202b46e5ab9e39422c`。

**交给执行方。** 调度端按清单的 `batches` 读取 10 批匿名号，每批 5 张缺陷图、3 张真实照片和 2 张生成参考图。两组分别独立回答 Q1–Q4，生成参考跳过 Q1，每批两组共 76 次会话，全批共 760 次。先核对整图读取参数一致，再按[四题任务书](../../docs/SalArt-VQA整图与Agent主动观察四题对照任务书.md)执行。现有第一阶段运行器只适用原 16 张，后续需接入新清单并另存结果。模型只看当前题面和允许的图片，禁止传入候选分类、图库、答案或配对信息。

**计分。** 以 50 张缺陷图的四题全对率为主，另报 30 张真实照片的 Q1 误报率、20 对同场景图片的 Q4 双侧全对率，以及手部和其他部位的分项成绩。缺陷图中 48/50 为正方形，真实照片只有 1/30。解读 Q1 时需结合配对结果。样本中手部占比和全库不同，不能据此推算全库成绩。

从仓库根目录运行以下命令可离线校验清单，并从本地 Hugging Face 缓存导出复核图库。需要 Python 3.11+ 和 DuckDB。省略 `--gallery` 时仅重建或校验清单。已有文件内容不同时脚本会停止。

```powershell
python "experiments/SalArt-VQA缺陷检测与agy主动观察对照-20261226/四题对照_A整图与C主动选区_20261226/scripts/prepare_human_subset.py" --gallery D:/vqa_eval_workspaces/salart_v1_review
```

打开导出目录的 `index.html`，可按批次或类别查看原图、Q3 候选框和 Q4 人工描述，点击配对编号查看同场景参考。

## 7. 先测人物清单里的 20 对（已排期，尚未推理）

本轮只取第 6 节每批的两对生成图。按[20 对执行方案](四题对照_A整图与C主动选区_20261226/report/人物20对整图与主动观察执行方案.md)和[匿名调度表](四题对照_A整图与C主动选区_20261226/data/human_ac4_pairs20_schedule_public.json)依次完成 10 批，每批 28 次独立会话，合计 280 次。先核对第 1 批的读图参数与实际额度。主指标为同一对缺陷图和参考图的 Q4 双侧全对率。20 张参考图没有官方 Q1，无法据此计算 Q1 误报率。其余 60 张暂不执行。

## 8. 人物 20 对从第 37 次会话续跑

第 37 次会话（S0242、Q2、C）在请求第二个局部时少写了两层目录，读图被拒，没有返回答案。原运行 `人物20对整图与主动观察-20261226T112217Z` 保持停机。新运行 `人物20对短路径续跑-20261228T130318Z` 继承前 36 条有效记录的原始签名和事件，剩余 244 次用独立签名。新目录只保留一次任务标识，文件名改为 `img_full.png` 和 `img_w1.png` 至 `img_w9.png`，两组都要求逐字复制绝对路径。高清参数、逐文件白名单、工具顺序和权限拒绝停机规则不变。

[恢复入口](四题对照_A整图与C主动选区_20261226/scripts/human_pairs20_resume.py)限本机已核验的原始账本，依赖本地 20 对执行器、独立复核脚本和离线数据。执行器与复核脚本版本见新目录的 `report/preflight_inputs.json`。新目录的 `report/parent_incident.json` 保存原失败证据。批次完成后在 `output/batch_*_predictions.jsonl` 查看结果，全部完成后核对 `report/independent_review_final.json` 与 `analysis/metrics.json`。

在四题对照目录下查看最近状态，运行中不要启动第二个进程。只有在守护进程已退出、账本没有未决会话且无新协议错误时，才能用 `python scripts/human_pairs20_resume.py $run --continue-run` 继续同一个新目录。禁止改写原账本或重抽已回答题位。

```powershell
$run = "runs/人物20对短路径续跑-20261228T130318Z"
Get-Content -LiteralPath "$run/report/supervisor_status.jsonl" -Tail 3 -Encoding utf8
Get-ChildItem -Path "$run/logs/recovery_*.txt" | ForEach-Object { Get-Content -LiteralPath $_.FullName -Tail 5 -Encoding utf8 }
```

## 9. 人物 20 对在 node01 并发续跑

Windows 关机前已完成 42 次会话。第 43 次（S0242、Q3、A）在等待网络重试时中断，没有返回最终答案。服务器保留前 42 条的原始签名和 84 次读图记录，从第 43 次开始，补齐剩下 238 次。原账本只读，关机前最后一次调用缺少结束时的额度快照。

[服务器入口](四题对照_A整图与C主动选区_20261226/scripts/human_pairs_server.py)使用独立的 Linux 版 agy 1.6.4 和 `gemini-helium-high`。第 43、44 次依次验证 A、C 两组的读图权限和高清参数。通过后同一批最多同时做 4 道题，每道题仍按调度表先后运行 A 和 C，各开一个独立会话。题目之间的完成顺序可以变化。等待额度重置和网络重试都由服务器处理，关闭本地电脑不影响服务器进程。

从本机查看进度。第一行是累计已计分会话数，已含 Windows 的 42 条。第二行列出已领取、尚未落盘的会话编号。运行中的会话无需补跑。

```powershell
ssh -o ClearAllForwardings=yes sg 'cd /data/shangguanrz/pic-edit-experiments/SalArt-VQA缺陷检测与agy主动观察对照-20261226/人物20对服务器续跑-20261229T080200Z && PYTHONPATH="$PWD/runtime" python3 -B ac4/scripts/human_pairs_server.py status'
```

服务器上的 `tmux` 会话名为 `salart20_1229_0802`，运行日志在 `supervisor-01.log`。入口依赖该目录中的冻结脚本、独立评分器、原始分片和图片。用 `PYTHONPATH="$PWD/runtime" python3 -B -m pytest -q -p no:cacheprovider ac4/tests` 运行离线测试。

在服务器目录下查看 `ac4/runs/人物20对服务器续跑-20261229T080200Z/`。最终验收需核对 `report/independent_review_final.json` 和 `analysis/metrics.json`，共 280 次独立会话、560 次明确请求 high 的成功读图。按阶段比较耗时用 `analysis/timing_by_profile.json`。并发时各会话耗时相加会重复计算重叠时段。

## 10. 人物 20 对改为两台机器分批并发

本轮按本节执行。服务器负责第 1–5 批（第 1–140 次，含继承的 42 条），本机负责第 6–10 批（第 141–280 次）。两台机器分别用已登录的 agy 1.6.4 订阅，服务器最多并发 4 道题，本机最多 6 道。两组对同一道题的回答来自同一台机器。各批次保留原始匿名编号和人工标注，按题号合并。两边分别记录额度，不能把两个余额相减来估计消耗。

[分批入口](四题对照_A整图与C主动选区_20261226/scripts/human_pairs_split.py)在服务器账本上限制可领取的题号。第 5 批完成后，原服务器进程尝试领取第 6 批时会在调用模型前收到 `Batches 6-10 assigned to Windows`。只有前 5 批验收齐全、没有未决会话且未越界，才能判为服务器部分完成。本机首轮并发创建目录时触发路径检查，保留已完成的 2 条，先逐一核对剩余 138 个目录再续跑。没有启用 Codex 定时巡检。关机会影响本机负责的第 6–10 批。

在 `四题对照_A整图与C主动选区_20261226` 下运行第一条命令查看两台机器的进度。第二条命令通过已有的 `ssh sg` 连接取回已验收的批次，校验 SHA256，并按官方 Parquet 重新计分，不调用模型。

```powershell
$env:PYTHONUTF8 = "1"
python -B scripts/human_pairs_progress.py
python -B scripts/human_pairs_progress.py --collect
```

[合并程序](四题对照_A整图与C主动选区_20261226/scripts/human_pairs_merge.py)只纳入完整批次。阶段结果在 `runs/人物20对双机阶段验收-时间戳/`，最终结果在 `runs/人物20对双机全量验收-时间戳/`。查阅 `analysis/人物配对实验结果.md` 和 `analysis/review_cases.html`。全量验收须核对 280 条独立回答、560 次高清读图请求、10 批额度快照和两套计分结果。按平台和并发阶段拆分的耗时保存在 `analysis/timing_by_profile.json`。

2026 年 12 月 29 日已完成全部 20 对。[验收结果和 5 对分歧案例](四题对照_A整图与C主动选区_20261226/report/人物20对双机验收-20261229.md)中，Q4 双侧全对从 5/20 增至 8/20，95% 配对区间为 −5 至 +35 个百分点。服务器完成前 5 批后进入第 6 批额度等待，未领取任何本机题目，已结束等待进程。两台机器均无未决会话。

## 11. 补测 60 张并汇总人物 100 张

沿用 [人物 100 张清单](四题对照_A整图与C主动选区_20261226/data/human_ac4_100_public.json)，复用第 10 节通过验收的 280 条记录。新测 30 张缺陷图和 30 张真实照片，逐图完成 Q1–Q4，两组新增 480 次独立作答。服务器处理原清单第 1–5 批的未配对图片，本机处理第 6–10 批。每台机器各 15 张缺陷图、15 张真实照片。两组在同一台机器上按题串行，批内每个题号都有一半图片先跑 A。日志沿用了旧脚本的分母 280，新增会话编号为 281–760，进度以两份账本的 scored 计数为准。

本机运行目录为 `runs/人物100张补测60张-20261229T090400Z`，服务器使用第 9 节目录下的 `ac4/runs/` 同名目录。两侧共用已核验的脚本、五个原始分片和独立评分器。在四题对照目录中查看两边进度，或在结果已齐时手动复核。

```powershell
python -X utf8 -B scripts/human100.py status
ssh -o ClearAllForwardings=yes sg 'cd /data/shangguanrz/pic-edit-experiments/SalArt-VQA缺陷检测与agy主动观察对照-20261226/人物20对服务器续跑-20261229T080200Z && PYTHONPATH="$PWD/runtime" python3 -B ac4/scripts/human100.py status'
python -X utf8 -B scripts/human100_results.py collect
```

[执行器](四题对照_A整图与C主动选区_20261226/scripts/human100.py)按两侧各自的额度窗口等待和续跑。只有确认没有活动进程、未决会话、权限或协议问题时，才可在对应机器用 `run` 恢复。已启动的本机 `join` 只等本轮数据齐全后合并一次，不另行调用模型。[汇总程序](四题对照_A整图与C主动选区_20261226/scripts/human100_results.py)检查 760 次会话和 1,520 次高清读图，并与原始人工答案独立比对。结果保存在本机运行目录的 `analysis100/`，包括 `人物100张评测结果.md`、`metrics.json`、`predictions.jsonl` 和 `verification.json`。Q1 只计 80 张，Q2–Q4 各计 100 张，配对指标仍计 20 对。

### 12 月 29 日 22:23 双机续跑

当前运行目录为 `runs/人物100张补测60张词界续跑-20261229T142220Z`。第 11 节原账本保留不动。服务器的旧检查把英文题面里的 “arm appears” 误判为组名。修正后只匹配完整组名，官方选项、读图权限和模型不变。[续跑入口](四题对照_A整图与C主动选区_20261226/scripts/resume_human100.py)核对原账本 SHA256，保留本机 36 条和服务器 64 条记录及原始签名。以下命令只查进度，两端 scored 之和加上原先的 280 条即为总进度。

```powershell
python -X utf8 -B scripts/resume_human100.py status
ssh -o ClearAllForwardings=yes sg 'cd /data/shangguanrz/pic-edit-experiments/SalArt-VQA缺陷检测与agy主动观察对照-20261226/人物20对服务器续跑-20261229T080200Z && PYTHONPATH="$PWD/runtime" python3 -B ac4/scripts_resume_142335/resume_human100.py status'
```

12 月 30 日已完成[人物 100 张验收](四题对照_A整图与C主动选区_20261226/report/人物100张双机评测验收-20261230.md)。原入口重复加载续跑模块，会把新账本误作旧账本。改用 `python -X utf8 -B scripts/human100_finish.py collect` 校验两段签名和原始标注，不会启动模型。结果在本机续跑目录的 `analysis100/` 下。760 次作答全部有效，缺陷图四题全对从 22/50 增至 24/50，95% 配对区间为 −6 至 +14 个百分点。

打开 `人物100张评测与逐图复核.html` 可按图片类型、题号和纠错方向筛选。跨机器查看时解压 `SalArt-VQA-100.zip`，打开 `index.html`。用 `python -X utf8 -B scripts/human100_gallery.py` 验证图片和离线包。脚本读取旧 20 对的输入、本机续跑输入和从服务器同名运行目录 `input/assets/` 取回的 `server-assets/`，逐次核对 1,520 次读图哈希。图片及完整预测只保留在实验环境。

## 12. 人物 100 张加测 B 组预定双窗

复用第 11 节原始 A/C 预测，SHA256 为 `6fc00b2a62771f8fb26d6539ddb164972253d03baa04068923faa157a7e00cab`。B 组按匿名图号与固定种子 20261226 从九窗中无放回抽两个。每张图四题沿用相同的窗口和顺序，生成参考图没有 Q1。B 先读整图再依次读取这两窗，每次明确请求 high。Q3 从官方候选框图裁窗，其他题从原图裁窗。选窗时不使用图像、人工标注和 A/C 答案。

本轮目录是 `runs/人物100张B组预定双窗与ABC汇总-20261230T104000Z/`。冻结的 `data/plan.json` 以 C 的实际运行平台分配同一道题，本机 211 次，服务器 169 次。A/C 已有 760 次会话，B 新增 380 次，最终检查 1,140 个不同会话及 2,660 次成功读图。B 是后补实验，模型版本标识相同也不能排除时段和服务变化。三组对照重点比较 C 与 B，分开报告预定局部相对整图、主动选区相对整图的差值。

本机首次运行时有 4 次断流，无最终答复。第 276、278 次经 CLI 日志确认为网络错误。原账本保留，派生账本 `output/network_resume.sqlite` 继承 105 个已回答题位。原始错误、证据摘要和重新分类保存在 `report/reviewed_transport.json`。服务端沿用独立账本。不要同时启动原本机执行器和续跑入口。

在四题对照目录下用以下命令查看进度。两端都结束后，如果没有活动合并进程，可用最后一条命令离线复核并重新生成对照页。复核要通过 SSH 取回服务器的脱敏预测，无需调用模型。

```powershell
python -X utf8 -B scripts/human100_b_resume.py status
ssh -o ClearAllForwardings=yes sg 'cd /data/shangguanrz/pic-edit-experiments/SalArt-VQA缺陷检测与agy主动观察对照-20261226/人物20对服务器续跑-20261229T080200Z && PYTHONPATH="$PWD/runtime" python3 -B ac4/abc_1230/human100_b.py status'
python -X utf8 -B scripts/human100_abc.py collect
```

[固定窗口执行器](四题对照_A整图与C主动选区_20261226/scripts/human100_b.py)和[三组汇总入口](四题对照_A整图与C主动选区_20261226/scripts/human100_abc.py)依赖本机冻结的 20 对评测脚本、原始数据分片、旧运行图片和独立复核器。合并结果在 `analysisABC/` 下。打开 `人物100张ABC三组评测.html` 查看总分和逐题窗口，跨机器查看时解压 `SalArt-ABC-100.zip` 并打开 `index.html`。图片、完整日志和逐条预测不提交 Git。
