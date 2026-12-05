# iper_v6_native_20k_v1/ —— DeepGen V6.3 原生 20,000 步正式训练基准

## 实验目的
验证 Unified SMPL-X Adapter V6.3 在大规模步数（20,000 steps）下的长程动态、收敛曲线与图像保真度上限，作为 DeepGen 单人姿态编辑的正式基准。

## 里面有什么
- 检查点：`checkpoint_best.pt`、`checkpoint_last.pt`、`adapter_step_12000.pt`（各约 1.59GB）。
- `three_row_showcase/`：148 张三行演变对比拼图（Step 0/4k/8k/12k/16k/20k），含 `metrics_summary.json`。
- `heldout_test_step_20000/`：Held-out 测试生成产物。
- `multistage_evolution_showcase/`：多阶段演变展示。
- 日志：`iper_v6_native_20k_v1_launcher.log`、`showcase_eval.log`、`showcase_gen.log`。
- `top_candidate_pairs.jsonl`：候选配对清单。

## 关键结论
来自 `three_row_showcase/metrics_summary.json`（样本 `001_3`）：Step0 **16.75 dB** → 4k **26.59 dB**（关键收敛拐点）→ 8k 27.68 → 12k 27.49 → 16k **28.20 dB（全程峰值）** → 20k 27.82 dB。4k 步完成骨架粗对齐，12k~16k 服装纹理与边缘最自然，过训不再显著提升。

## 与其他实验的关系
属于**技术线 1**"DeepGen V6 单人长程训练族"的核心基准。注意：`iper_v6_20k_eval_final` 评估时记录的 `adapter_checkpoint` 为 `adapter_step_20000.pt`，但本目录磁盘当前仅保留 `adapter_step_12000.pt` + best/last（step_20000 权重疑似已归档清理，详见总报告）。
