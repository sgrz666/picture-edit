# iper_v6_20k_eval_step4000/ —— Step4000 检查点评测与显存悬崖复现分析

## 实验目的
加载 `iper_v6_native_20k_v1` 的 Step4000 检查点进行 held-out 评测，并在 80GB 显存设备上复现/分析加载阶段偶发的显存异常。

## 里面有什么
- `iper_v6_20k_eval_step4000.log`：评测脚本运行日志（关键证据）。
- `images/`：仅含 `README.md` 占位，**无实际生成图**（评测中途崩溃）。

## 关键结论
日志确认评测脚本在 `eval_iper_v6.py` 将检查点 `.to(device)` 时触发 **`torch.OutOfMemoryError`**：尝试分配 432 MiB，而 GPU 0 总容量 83.05 GiB 中仅剩 297.69 MiB 可用（其余被同机多进程占用）。评测因此中断，**未产出定量结果**。该现象揭示了 Diffusers Pipeline 在连续大批量生成、未强制清理缓存上下文时的显存碎片化风险，推动了后续评估脚本中增加 `torch.cuda.empty_cache()` 的调度策略。

## 与其他实验的关系
属于**技术线 1**"DeepGen 定量评测与消融族"，是 `iper_v6_20k_eval_final` 的对照/故障分析实验，专用于暴露显存悬崖问题。
