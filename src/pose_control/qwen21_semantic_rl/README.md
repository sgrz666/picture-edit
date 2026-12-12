# Semantic Feedback-guided Flow RL

这条实验线使用 Qwen-Image-2.1 原生多图条件。默认训练目标为 DiT LoRA，实验从 `configs/semantic_feedback_rl.yaml` 读取基座 manifest SHA、LoRA 配置、精度和采样参数。运行入口为 `scripts/train/train_semantic_feedback_rl.py`。

## 多图 Rollout

在服务器 `qwen21` 环境中运行。Source 可以使用独立的矩形画布。Pose 须与目标画布同尺寸。各输入边长须为 32 的倍数。Pose 条件图用项目的 `scripts/data/generate_sdpose_skeletons.py` 生成。

运行时校验基座 manifest 及其中每个文件的 SHA256。`check-env --skip-model` 可单独执行该检查。

```bash
PYTHONNOUSERSITE=1 ~/nihaochen/envs/qwen21/bin/python scripts/train/train_semantic_feedback_rl.py rollout \
  --source /data/path/source.png --pose /data/path/pose.png \
  --prompt 'Keep the person and background from image 1. Follow the pose in image 2.' \
  --height 512 --width 512 --steps 6 --group-size 8 --seed 42 \
  --output /data/shangguanrz/pic-edit-experiments/semantic-feedback-flow-rl/runs/rollout-example
```

`--ode` 运行全 Euler 采样，仅输出生成结果。默认 SDE 按组轮换配置中的步索引，`--group-index` 决定本组使用的索引，第一步索引为 0。`--official-parity` 先用同 prompt、同 seed 和两张与官方参考尺寸一致的图运行 6 步 ODE 对齐门禁。`--save-all-steps` 可附存每一步的目标 latent。

每组有一份 `run.json` 和编号候选目录。候选的 `rollout.json` 绑定图像、轨迹、条件、策略和实际采样参数。`trajectory.pt` 保存目标终态，以及各 SDE 步的输入、实际采样动作和旧策略逐 token 对数密度。整个 SDE 组首次重放均通过配置的误差门限后才写入 `run.json`。

## Judge 配置

在服务器使用 Qwen21 环境，DeepSeek 凭证依次从 `DEEPSEEK_API_KEY`、`DEEPSEEK_API_KEY_FILE` 和 `~/.secrets/deepseek_api_key` 读取。付费进程共享配置的 `judge.cache_root`，预算账本 `budget.sqlite3` 跨重试和重启累计。账本使用 DeepSeek 公布的高峰费率估算费用上界。默认上限为 3000 万 tokens 及 ¥150。[官方费率](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)

外部 Judge 接受绑定 SHA256 的图像，不限制上送类别，真人 RGB、合成图和骨架图均可。每组根据原图、目标姿态和指令锁定 Rubric 后，再按同一规则评价各候选。结果记录 `rubric_sha`、请求状态、用量、时延及各区域的分数来源。JSON 无效、图像校验失败或不在该次运行的 `judge.allowed_upload_classes` 列表内时标记 `invalid`，训练数据须跳过该结果。

[Judge 双语模板](../../../research/semantic-feedback-flow-rl/judge_prompts.md) 与 [JSON Schema](../../../configs/semantic_feedback_rl_judge_schema.json) 定义提示词和结构约束。分数的 token 概率质量达到 90% 且成功对齐到该区域数字时采用概率期望分，其余有效评分使用离散值。遮挡等不可评分区域的分值为 `null`。

## 合成集校准

在服务器的隔离代码快照中运行。两个命令分别使用新的数据目录和报告目录。

```bash
PYTHONNOUSERSITE=1 ~/nihaochen/envs/qwen21/bin/python scripts/train/train_semantic_feedback_rl.py make-synthetic-data \
  --output /data/shangguanrz/pic-edit-experiments/semantic-feedback-flow-rl/runs/stage1-data-example --device cuda:0

PYTHONNOUSERSITE=1 ~/nihaochen/envs/qwen21/bin/python scripts/train/train_semantic_feedback_rl.py judge-test \
  --manifest /data/shangguanrz/pic-edit-experiments/semantic-feedback-flow-rl/runs/stage1-data-example/manifest.json \
  --output /data/shangguanrz/pic-edit-experiments/semantic-feedback-flow-rl/runs/stage1-score-example
```

默认每组生成六张 512×512 候选，6、8、20 步各两张。每张候选评分三次。运行从锁定的合成清单验证每张图的 SHA256，再创建共享 Rubric。检查 `judge_stage1.md`、`study.json` 及 `judgments.jsonl`。人工盲评材料在 `blind/`，编号映射单独保存于 `blind_key.json`。使用 `--mock` 可离线检查入口和报告。

双人手部交互校准可以使用 `make-synthetic-data --profile dual-contact --sources-per-scene 2 --candidates-per-group 3`。该配置先用 SDPose 验证两人可见手部的距离，再保存可用于 `judge-test` 的清单。

## 空间 RL

使用一份或多份已校验的合成目录清单，指定其中的条件组。每个候选的 Replay 只使用原始条件和当前 cohort 的旧策略版本。

```bash
PYTHONNOUSERSITE=1 ~/nihaochen/envs/qwen21/bin/python scripts/train/train_semantic_feedback_rl.py spatial-rl \
  --manifest /data/path/stage1-data/manifest.json --group-id single-004 \
  --manifest /data/path/stage1-contact-data/manifest.json --group-id dual-contact-002 \
  --output /data/shangguanrz/pic-edit-experiments/semantic-feedback-flow-rl/runs/spatial-smoke-example \
  --device cuda:0 --steps 6 --updates 2
```

运行保存每组的 `advantage.png`、`credit.json`、随机转移和候选图。顶层 `run.json` 记录首次回放误差、梯度、冻结权重校验、显存、账本和 Checkpoint SHA256。精确断点续训传入对应的 `--config` 和 `--resume`。导出旧组的优势图时，`advantage --group <batch-dir/group-id> --output <新 PNG 路径>` 读取原运行的 `config.json`。

## Teacher 纠错

`correct` 对满足坏例选择条件的候选做一次纠错，可用 `--case-id` 指定候选。模式包括 `prompt_only`、`image_conditioned` 和实验性的 `mask_guided`。使用 `--teacher-lora` 和 `--teacher-sha` 锁定 Teacher，`--input` 依次接收合成清单、候选 Critique 和冻结 Rubric。

`correction-ablation` 对每个坏例生成 A0–A6 各一张，固定同一 seed 和步数。检查 `ablation.jsonl` 的逐臂分数和门禁、`correction_comparison.png` 的对照图、`teacher_evidence.json` 的配对结论。质量门和 Y1 空间 mask 均通过的语义样本写入 `corrections.jsonl`，并生成可校验的提交记录。

`segmented-review` 读取消融运行和上述输入三元组。它用已锁定的实例分割模型为两侧前景划定支持区，重新计算 Source A 背景门，并在新目录保留逐项证据。

## Correction SFT

`correction-sft --dataset <corrections.jsonl> --init-lora <父 LoRA> --init-sha <SHA256> --mode feedback_free --steps 5 --output <新目录>` 使用通过门禁且绑定 Y1 掩码的训练样本。模式 A 的选项为 `feedback_conditioned`，条件包括 Y0 和纠错提示。模式 B 的 `feedback_free` 条件为原图、姿态和原指令。

四种加权方式可用 `--weighting` 选择。默认 `region_balanced_v1` 在各有效区域内取均值，并保留错误区域外的全局监督。检查 `run.json` 的损失、梯度、数据与父权重摘要，以及重载 Checkpoint 后生成的 `smoke.png`。

## Semantic Velocity Distillation

`distill` 读取同一份合格纠错数据，使用 `--init-lora` 和 `--init-sha` 锁定 Student，用 `--teacher-lora`、`--teacher-sha` 和 `--teacher-evidence` 锁定 Teacher 与对照证据。`--mode offline` 从加噪 Y1 选状态，`--mode on_policy` 从当前 Student 新采样的轨迹选状态。两路用相同的 latent、时间步和调度参数比较速度预测。

正式蒸馏使用有效配对证据，并由配置显式启用。小规模机制验证使用 `--mechanism-smoke`，其运行记录包含所用条件、轨迹来源、梯度与实际 Checkpoint。

## 联合训练、队列和留出集

`joint` 支持 `--schedule alternating` 和 `summed`，按配置组合空间 RL、Correction SFT、速度蒸馏及参考 KL。运行记录含各项梯度范数和两两余弦。每次策略更新使用当前 LoRA 新生成的随机转移。输入按照启用的损失提供，包括 `--manifest`、`--group-id`、`--dataset` 和 SHA 锁定的 Teacher。

文件队列由 `queue-submit` 写入、`queue-run` 领取并处理。载荷为 JSON，`args` 放对应子命令的参数，`config` 可指定绝对路径。类型 `judge`、`teacher`、`dataset`、`rollout` 分别执行评分、纠错、合成数据和采样。带随机转移的 Rollout 需要在提交和领取时对齐策略版本。用 `queue-status` 查询结果，用 `queue-retry` 重新提交失败记录。

`eval --manifest <清单> --group-id <留出组> --init-lora <Student> --init-sha <SHA256> --steps 20 --seed <种子> --output <新目录>` 以原提示词和 Source、Pose 推理。添加 `--baseline-lora` 和 `--baseline-sha` 可与固定父权重进行同种子对照。查看输出的指标 JSON、图像和对比预览。

## 测试

本地 PowerShell 可运行定向测试。

```powershell
$tests = @(rg --files tests -g 'test_semantic_rl_*.py')
python -m pytest -q @tests
```

服务器可设置 `SEMANTIC_RL_TEST_DEVICE=cuda`，同时检查已安装 Diffusers 的实际 token 布局。
