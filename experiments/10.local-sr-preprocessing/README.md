# 10. local-sr-preprocessing —— 局部超分数据预处理实验族

本地轻量索引；大体积产物在 `/data/shangguanrz/pic-edit-experiments/local-sr-preprocessing/`。

## 实验

- `local-sr-kandinsky-pilot-20261130` — Kandinsky ImageSR 2.0 对 Face/Hand ROI 做 ×1/×2/×4 超分，100 张 Bilibili 训练帧，ArcFace / DINOv2 / landmark / HR→LR PSNR-SSIM 评估。
  物理落点：`/data/shangguanrz/pic-edit-experiments/local-sr-preprocessing/local-sr-kandinsky-pilot-20261130/`
  结论：Bicubic baseline 全指标优于 SR 变体，不建议接入训练 Pipeline；第三阶段 Adapter 消融未执行。
