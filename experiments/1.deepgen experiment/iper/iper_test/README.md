# iper_test/ —— 512×512 分辨率 DeepGen 适配器直出效果测试

## 实验目的
在 512×512 分辨率下测试 DeepGen V6 适配器直出（源人物姿态重定向）的实际视觉效果，留存多视角编辑样本。

## 里面有什么
- `deepgen_left_arm_result.png`：左臂视角姿态编辑结果。
- `deepgen_native_result.png`：原生适配器直出结果。
- `deepgen_viewer_right_result.png`：右臂视角编辑结果。

## 关键结论
本目录为视觉样本留存，无结构化定量 JSON；生成质量与姿态贴合度的系统定量结论见 `iper_v6_20k_eval_final` 等评测实验及 [../README.md](../README.md) 矩阵。

## 与其他实验的关系
属于**技术线 1**的"DeepGen 定量评测与消融族"中的快速视觉验证，与 `iper_test_1024` 构成分辨率对照。
