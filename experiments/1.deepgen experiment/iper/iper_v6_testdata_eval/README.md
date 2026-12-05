# iper_v6_testdata_eval/ —— V6 测试数据（testdata）50 样本定量评测

## 实验目的
在另一组测试数据（testdata）上对 V6 适配器做 50 样本 held-out 定量评测，验证受控 vs 无控制在外推测试集上的泛化表现。

## 里面有什么
- `eval_metrics.json`：评测结果，含 `summary`（Adapter ON）、`summary_adapter_off`、`per_sample` 等。
- `conditions/`：约 2 万个离线条件特征缓存条目。
- `images/`：50 张生成图。
- `testdata_eval.log`：评测日志。

## 关键结论
来自 `eval_metrics.json`：
- **Adapter ON**：PSNR **24.28 dB**、SSIM 0.9759、MAE 6.91。
- **Adapter OFF（基座直出）**：PSNR 17.35 dB、SSIM 0.8733、MAE 16.06。
- 受控相对基座约 **+6.9 dB**，与 `iper_v6_20k_eval_final`（dev-val，24.00 dB）结论一致且略高，说明在 testdata 上泛化稳定。

## 与其他实验的关系
属于**技术线 1**"DeepGen 定量评测与消融族"，与 `iper_v6_20k_eval_final`、`iper_v6_20k_eval_step4000` 同属 V6 定量评测矩阵。
