# Qwen2.1 三图纯视觉上下文交互迁移验证 (Qwen-Only 3-Image Pilot)

## 1. 实验目的
验证在完全**不使用显式骨架/SMPL-X 几何引导**、仅向 Qwen-Image-2.1 基座模型输入 3 张 RGB 图像（`<image1>` Source A、`<image2>` Source B、`<image3>` 目标交互图 C）并配合四段式方案 A 提示词的情况下，模型是否能直接依靠视觉注意力和语义上下文完成双人交互姿态迁移。

## 2. 目录结构与文件说明
- `scripts/run_3image_qwen_only.py`：3 图 Qwen-Image-2.1 原生推理脚本，支持 Diffusers 官方管道与 CPU Offload。
- `output/`：对应运行产物 `/data/shangguanrz/pic-edit-workflow-v2/runs/qwen_only_3image_hug_768/`：
  - `generation/qwen_only/final_canvas.png`：生成的全画幅画布图（608x1024）。
  - `generation/qwen_only/generation.json`：生成元数据、参数与耗时统计（耗时 65.1s）。
  - `evaluation/qwen_only/evaluation.json`：量化评测指标。
  - `evaluation/qwen_only/pose_overlay.png`：DWPose 关键点投影复核图。

## 3. 关键结论与实测数字
在 Seed 42、分辨率 768（Canvas 608x1024）、30 步推理下，纯视觉 3 图路线展现出极其鲜明的特性对比：

| 指标维度 | 5-ref Native V5 (带 Q4 动作) | 3-ref Qwen-Only (纯视觉 A+B+C) | 差异与工程洞察 |
| :--- | :---: | :---: | :--- |
| **身份保持度 (ArcFace Cosine)** | [0.407, 0.271] | **[0.805, 0.744]** | **极其显著提升 (+0.40 ~ +0.47)**。直接通过视觉上下文关注高分辨率面部，无适配器扰动。 |
| **男女交叉特征混淆** | 交叉项 ~0.10 | **交叉项仅 0.08 ~ 0.09** | 纯视觉模式下人物身份隔离极其干净，各自继承 A 与 B。 |
| **姿态对齐度 (PCK@0.2)** | **61.1% / 46.7%** | 20.0% / 5.6% | **缺乏像素级对齐约束**。Qwen 原生能理解并生成“拥抱”，但在像素级关节坐标上与 3D 真值存在漂移。 |
| **关节误差 (MPJPE)** | **55.7px / 60.3px** | 104.9px / 137.7px | 关节误差高出约 50~70px，肢体空间缩放与真值不完全重合。 |
| **背景保真度 (MAE / PSNR)** | **9.42 / 19.40dB** | 24.37 / 14.98dB | 无显式背景 Mask 锁定时，Qwen 自动重绘了局部背景光影以融入人物。 |
| **端到端生成耗时** | 425s (含特征提取) | **65.1s** | **提速 6.5 倍**。完全跳过了复杂的前置 3D 重定向和适配器前向。 |

## 4. 与其他实验的关系
- **上游**：对比 `runs/prompt_v2_pilot_hug_768`（5-ref Native V5，有 Q4）与 `runs/prompt_no_q4_hug_768`（5-ref Native V5，无 Q4）。
- **定位**：证明了“纯 3 图视觉上下文”在**面部身份和自然质感**上具有碾压级优势，但在**像素级严密几何控制（SMPL-X 严丝合缝）**上仍需显式几何先验配合。
