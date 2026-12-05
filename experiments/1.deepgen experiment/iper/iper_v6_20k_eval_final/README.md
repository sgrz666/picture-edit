# iper_v6_20k_eval_final/ —— V6.3 最终权威 50 样本定量打分（受控 vs 无控制）

## 实验目的
在 50 个未参与训练的 iPER 验证对上，严格对比开启 Adapter（姿态注入）与关闭 Adapter（基座直出）的定量质量，为论文与技术评审提供决定性证据。

## 里面有什么
- `eval_metrics.json`：核心评测结果，含 `summary`（Adapter ON）、`summary_adapter_off`、`per_sample`、`adapter_checkpoint` 等。
- `images/`：50 张高质量测试生成图。
- `iper_v6_20k_eval_final.log`：评测过程日志。

## 关键结论
来自 `eval_metrics.json`：
- **Adapter ON**：PSNR **24.00 dB**、SSIM 0.9811（skimage 0.9133）、MAE 6.15、MSE 270.10。
- **Adapter OFF（基座直出）**：PSNR 16.93 dB、SSIM 0.9005、MAE 14.36。
- 受控适配器带来 **+7.07 dB PSNR 绝对提升**，像素级 MAE 降低约 **57.2%**。
- 所用检查点记录为 `adapter_step_20000.pt`（由 `iper_v6_native_20k_v1` 训练产出；该 step 权重当前在 native 目录磁盘未保留，见总报告）。
- 注意：本实验评测的是 **dev-val 验证集，并非 test 集**（总矩阵已标注）。

## 与其他实验的关系
属于**技术线 1**"DeepGen 定量评测与消融族"，是 V6 单人适配器的最终权威定量结论。
