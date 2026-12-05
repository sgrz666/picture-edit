# qwen21_hi4d_dual/ —— Hi4D 双人复杂交互与物理接触姿态控制

实验目的
- 突破单人编辑边界，在 Hi4D 数据集上训练双人复杂姿态（拥抱/推拉/太极）控制器，解决双人空间重叠、物理接触与身份互换（Identity Swap），并用回放排练（Rehearsal Replay）防单人能力遗忘。

里面有什么
- `run_manifest.json`：架构记录——基座 Qwen-Image-2.1，初始化继承自 `qwen21_iper_body/full_20k/checkpoint_best.pt`，max_steps 10000、stage1_steps 2000、混入 iPER 单人样本做回放；含 git_head 与实现 sha256。
- `single_hug_overfit/`：**核心权重 `checkpoint_best.pt`（约 1.45 GB）**、`report.md`、`validation_full.json`、`train_metrics.jsonl`。
- `single_pair14_action_v2_overfit/`：动作 prompt v2 过拟合权重 `checkpoint_best.pt`、`eval_seed42/summary.json`、`prompts_train/val.jsonl`、`stage1_superseded_after_step100.jsonl`。
- `single_hug_eval/`、`single_hug_eval_seed43/`：单人拥抱评测。
- `prompt_audit_pair14/`、`prompt_audit_pair14_v2/`、`action_prompt_v2/`、`action_prompt_v2_smoke/`：动作提示词审计与 v2 实验。
- `train_metrics.jsonl`：训练指标。

关键结论
- `single_hug_eval/summary.json`（checkpoint_step 300，1 对）：双人检测人数 2.0、**Identity Swap = 0.0**（无身份互换）；Body 身份保持 A 0.850 / B 0.857；background_mae 4.06（full 提示词）。物理接触距离误差 0.113~0.117（[../README.md](../README.md) 第 6.1 节）。全提示词两阶段下 Person A 身份保持率 0.869、Person B 0.741。

与其他实验的关系
- Qwen-Image-2.1 双人交互与物理接触族（[../README.md](../README.md) 第 6.1 节），初始化来自 `qwen21_iper_body`。与 `qwen-2.1-test`、`qwen21_dual_v8` 同属双人方向。见 [../../README.md](../../README.md)。
