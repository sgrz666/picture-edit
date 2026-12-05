# qwen21_dual_prompt_pilot/ —— 双人提示词（short vs structured）对照 Pilot

本目录是分组 4 下的"双人提示词对照"Pilot 实验，研究变量是**提示词写法**而非网络结构：在完全相同的双人适配器训练流程上，对比两种提示词模板——`short`（一句话概括动作，如 "Make the two existing people hug. Preserve each person's face, hair, clothing and body identity..."）与 `structured`（在 short 基础上追加逐人 A/B 的空间与姿势细节描述，如 "A is the person on the left... A keeps the left hand at chest level..."）——对双人姿态控制精度、物理接触与身份防互换的影响。目标是判断"把动作写细"能否缓解 dual v8 暴露的双人检测不稳 / face swap 问题。

注意：本目录**顶层没有** README 与 summary，实际运行实体在子目录 `20261013_v1/`；研究侧证据（数据集、代码完整性审计、评估日志与快照）在仓库根的 `research/qwen21_dual_prompt_pilot_20261013/`，不在 experiments 树内。

## 里面有什么（实际在 `20261013_v1/`）

- `short/`、`structured/` —— 两个提示词分支各 300 步训练产物：`real_model_gates.json`、`training_complete.json`、`train_metrics.jsonl`、分支 `run_manifest.json`。`training_completion_audit.json`（研究侧）确认两分支均实际完成 300 步，best_step 均为 50（best_validation ≈ 0.112）。
- `native_cache/`、`cache_manifest.json`、`shared_schedule.json`、`run_manifest.json` —— 训练配置、缓存与调度（dataset_schema_version = `hi4d_dual_prompt_pilot_v1`，数据集来自 `research/.../data/dataset.json`）。
- `test_pair00_v1/`、`figures_v1/`、`training_complete.json` —— 测试对产物与对比图。

## 与上下层的关系

- 上游（warm start）：`experiments/3.singel man/qwen21_iper_body/full_20k/checkpoint_best.pt`（`research/.../setup.json` 记录其 sha256 为 `9c2a274a...`，并确认 dual 运行时相关代码文件 sha 未变，即"baseline 完整性"通过）。
- 研究侧：`research/qwen21_dual_prompt_pilot_20261013/`，其中 `selected_prompts.md` 给出 short/structured 逐样本精确提示词对照，`training_completion_audit.json` / `evaluation_result.json`（exit 0，耗时约 370 s）给出训练与评估的完整性证据。
- 平行/下游：承接 `qwen21_dual_v8`（同一 dual 适配器方向，门禁待打磨）；结论预期回馈到 `qwen21_hi4d_dual` 的训练提示词设计。

## 注意与坑

- 本目录名带尾部空格（`4.two-man/qwen21_dual_prompt_pilot`），shell 操作需引号包裹。
- 顶层无 README/summary，阅读证据请以 `20261013_v1/` 内 json 与 `research/qwen21_dual_prompt_pilot_20261013/` 为准；不要把研究侧目录误当实验目录改名或移动。
- 两分支 best 均在 step 50（而非末步），说明 300 步内已过早收敛/过训，引用 loss 曲线时注意 best 选取口径。
- 本 Pilot 只换提示词、不动网络架构，因此它的结论是关于"提示词信息量"的，不能替代 dual 适配器结构本身的门禁验证。
