# 实施方案与模块架构（Implementation Plan）

> 本方案独立于仓库已有 `native_v62` / `native_v91` / `native_rl` 链路。下文列出各模块设计、DeepSeek API 实测规格、密钥与预算规则，以及随进度更新的阶段验收表。

## 1. DeepSeek API 实测规格（2026-12-11 验证）

通过 `GET https://api.deepseek.com/models` 与 `POST https://api.deepseek.com/chat/completions` 实测确认：
- **模型可用性**：
  - `deepseek-flash`（`DeepSeek-V4.1-Flash`）：支持 `input_modalities: ["text", "image"]`，上下文 1M，最大输出 384K，支持 `reasoning_effort`（`low`/`high`/`max`）。
  - `deepseek-v4-pro`：仅支持 `["text"]`，**不可用于图像裁判**。
- **结构化输出与多图能力**：
  - 实测支持 `response_format: {"type": "json_schema", "json_schema": {"name": ..., "strict": True, "schema": ...}}`（且兼容 `json_object`）。
  - 实测单次请求发送 6 张 base64 PNG 返回 `{"count": 6}` 成功；官方上限为单请求最多 600 张图、单张 base64 ≤ 32 MiB、请求体 ≤ 48 MiB、单边 ≤ 8192 px（≥15 图时 ≤ 4096 px）。
- **`logprobs` 与 `reasoning_tokens` 注意事项**：
  - 实测 `logprobs=True, top_logprobs=3` 返回每个生成 token 的字节与对数概率。 `reasoning_tokens` 计入 `max_tokens` 配额（实测 `max_tokens=100` 时 content 为空，`1000` 时恢复完整短 JSON）。Critique 使用 `max_tokens >= 3072` 与 `reasoning_effort="low"`。
- **定价与限流（`api-docs.deepseek.com`）**：
  - `deepseek-flash`：空闲时段（非工作日 9-12 / 14-18 点）输入缓存未命中 1 元/M、命中 0.02 元/M、输出 4 元/M；高峰时段 2 元 / 0.04 元 / 8 元。并发默认上限 2500，超限返回 HTTP 429。

## 2. 安全、密钥与预算

1. **API Key 管理**：
   - 服务器已建 `~/.secrets/deepseek_api_key`（权限 `chmod 700 ~/.secrets`、`chmod 600`）。
   - 客户端按 `DEEPSEEK_API_KEY` → `DEEPSEEK_API_KEY_FILE` → `~/.secrets/deepseek_api_key` 优先级读取；禁止在代码、配置文件、命令行参数、日志、缓存和 `run.json` 中写入密钥。单元测试强制扫描序列化输出不含 `sk-` 前缀。
2. **图像上送（`judge/auth.py`）**：
   - 外部 Judge 不限制上送类别，小红书、B 站、Hi4D、InterHand 等真人 RGB 可直接上送。2026-12-12 应用户要求取消原禁令，客户端不再内置白名单。
   - `judge.allowed_upload_classes` 默认为 `null`，表示不限制。填写类别列表后，仅该次运行的外部请求收窄到列表内类别，其余返回 `status="invalid", error="upload_not_authorized"`。
3. **API 预算硬熔断**：`judge.budget` 默认设 `max_total_tokens: 30_000_000`、`max_cost_cny: 150.0`。请求发出前在共享 SQLite 账本预留额度，并按响应内用量结算。请求结果不明时保留预留额。费用上界使用官方高峰费率。[官方费率](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)

## 3. 代码包结构（`src/pose_control/qwen21_semantic_rl/`）

- `config.py`：加载 `configs/semantic_feedback_rl.yaml`，屏蔽敏感信息并计算 `run_signature`；校验各开关合法性。
- `lora.py`：自省 Qwen2.1 Transformer 所有 `nn.Linear`，提取默认 Attention + Image FFN 模块集合；PEFT LoRA 注入（rank=32, alpha=32, dropout=0, B 零初始化）；支持从已有 SFT LoRA（按 SHA 校验）恢复及冻结参数摘要校验（复用 `frozen_bfs_lora.py`）。
- `conditioning.py`：通用有序多图编码 `[source, pose, (interaction), (failed)]`；对齐 `native_v5` 无缩放 Canvas 编码与 `image_slot_spans` 校验；提供 `build_transformer_inputs()` 与仅截取 `[:, -th*tw:]` 的 `predict_velocity()`。
- `flow_sde.py`：Token 级 `transition_tokens()`（返回 `[B, T]` 对数密度）。
- `sampler.py`：Rollout 采样器，支持全 ODE（一致校验与评估）及指定/轮换步 Flow-SDE，保存完整采样轨迹、初始噪声 SHA、Scheduler 参数与 token 级 `Replay`，强制校验回放一致性 `|ratio-1| <= 1e-4`。
- `judge/`：`schema.py`（JSON 结构与交叉约束验证）、`prompts.py`（中英双语 Rubric/Critique 模板与 `PROMPT_VERSION`）、`auth.py`（图像 SHA256 绑定、解码与裁剪）、`backends.py`（DeepSeek / OpenAI-Compatible / Local Qwen-VL / Mock）、`client.py`（并发池、令牌桶限流、重试退避、内容寻址磁盘缓存、成本台账）、`logprob_score.py`（按 JSON `"score":` token 偏移提取真实概率期望分）、`rubric.py`、`critique.py`。
- `regions.py`：目标骨架资格判定、SDPose 匈牙利匹配与左右手按腕点距离纠偏、Judge bbox 交叉验证、膨胀/高斯软边缘、16×16 token 网格映射、重叠归一化与 Advantage Heatmap 渲染。
- `rewards.py`、`advantage.py`、`spatial_loss.py`：结构化区域与全局奖励（接入 `SDPoseWorker`、`IdentityMetric`、`background`）、区域级分组优势（含低方差置零与最少有效样本门槛）、两种空间 PPO 损失与参考 KL。
- `correction.py`、`gates.py`、`correction_data.py`：Teacher 三种纠错模式（`prompt_only` / `image_conditioned` / `mask_guided`）、多维度质量门（Judge 改善 + 不退化 + SDPose/ID/Background/hand_plausibility）、`semantic_correction_v1` 数据集读写。
- `sft.py`、`distill.py`、`joint.py`：Correction SFT（模式 A/B 及区域加权消融）、Semantic Velocity Distillation（offline / on-policy 独立开关 + Teacher 证据门控）、联合训练与梯度方向冲突监测。
- `queue.py`、`checkpoint.py`：基于文件的原子状态队列与完整断点续训（`.commit.json`）。
- 统一入口：`scripts/train/train_semantic_feedback_rl.py`。

## 4. 阶段验收追踪表（随进度实时更新）

| 阶段 | 核心交付与验收门禁 | 状态 | 实测记录 / 产物路径 |
|---|---|---|---|
| **Stage 0：调研与基建** | 10 篇论文 + 11 外部仓 SHA 核验、5 份文档、`~/.secrets` 安全投递 | **已完成** | `research/semantic-feedback-flow-rl/` |
| **Stage 0.5：环境与布局** | `check-env` 实测 Qwen2.1 target_modules、行优先打包、官方 6 步 ODE 与 G=8 首次逐 token 回放 | **通过** | [实机报告](../../experiments/semantic-feedback-flow-rl/report/smoke_report.md) |
| **Judge 单次实机校准** | 虚构人物图的一次 Rubric、一次 Critique、整图 bbox 和用量 | **通过** | 面部 IoU 0.577、5,121 tokens。[校准记录](../../experiments/semantic-feedback-flow-rl/report/smoke_report.md) |
| **Stage 1：Judge 验证** | 144 张姿态候选和 6 张双人手部接触候选，每张重复评分三次。核查稳定性、定位 IoU、独立指标、延迟、费用及盲评材料 | **通过** | 主数据有效 419/432，984 个区域的中位标准差 0.000。交互集有效 16/18，中位标准差 0.471。[实测与盲评记录](../../experiments/semantic-feedback-flow-rl/report/judge_stage1.md) |
| **Stage 2：空间 RL 验证** | 区域 Mask 映射、正负优势并存、G=8 两组两次更新、参考 KL 与断点恢复 | **通过** | 首次回放偏差 0。梯度范数 0.00167847、0.00141144。峰值分配 32.5473 GiB。[实机记录](../../experiments/semantic-feedback-flow-rl/report/smoke_report.md) |
| **Stage 3：语义纠错闭环** | 16 个坏例跑通 A0–A6 等预算对照消融，检验语义反馈净收益 | 已完成，稳定优势条件未达成 | 106/112 有效，11 个完整配对，6 个 A4/A5 合格修正样本。正式速度蒸馏关闭。[实机记录](../../experiments/semantic-feedback-flow-rl/report/smoke_report.md) |
| **Stage 4：纠错内化** | Correction SFT（A/B）与 Velocity Distillation（offline / on-policy）独立冒烟与无反馈 Student 评测 | **通过小规模机制验收** | SFT 两臂各 5 步且重载出图。蒸馏两臂各 3 步且重载 Checkpoint，均为机制验证。[记录](../../experiments/semantic-feedback-flow-rl/report/smoke_report.md) |
| **Stage 5：联合训练与汇总** | `joint` 交替训练、梯度冲突记录、无反馈 `eval` 出图与工程收尾 | **通过运行验收** | 真实 Judge 三次交替更新均通过。两组留出推理已完成，机制权重的 OKS、ID 与背景分较 Stage 2 基线下降。[完整记录](../../experiments/semantic-feedback-flow-rl/report/smoke_report.md) |

Stage 1 的 3,072-token 试运行首组有效 15/18，供应商回报的截断集中在长 Critique。正式评分从同一份数据清单、同一 Judge 和提示词版本重启，输出上限 6,144 tokens，最多八个并发请求，限流每分钟 60 次，继续累计原预算账本。试运行记录在 `runs/stage1-score-20261211T113925Z/`，正式运行在 `runs/stage1-score-6144-20261211T114305Z/`。
