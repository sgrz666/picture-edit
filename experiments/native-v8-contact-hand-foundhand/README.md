# Native V8 手分支 FoundHand SFT

复用 FoundHand 扩训的 5,346 对训练帧和 57 对留出帧，更新 Native V8 所用的 Contact Hand V3。A RGB 是 Qwen 源参考。B 的 SDPose Hand21 坐标和置信度进入手部控制分支，B RGB 用于 Region Flow Matching。每对来自同一场景的一位主体，占用 A-L、A-R 手槽。未标注的表面接触、3D 和外观裁片保持缺测。

## 父权重

- Native V8 锁定 `native-v8-contact-hand-s0-0FNKtMPu/output/native-v8-s0-verified.pt`，SHA256 `b6c83bf33f16c8541c11cd111965cb92652f0746f605911fea94fe49458289c6`。其 Native 路径来自 `bilibili20k-v7-dual192new.pt`，承接 Bilibili 20k 的主体能力和双人 192 步权重的 V7 新模块。
- 手部分支起点是 V8 当前使用的 `s0-enhanced-fixed-step100.pt`，SHA256 `09412998c70ba2673d6ab7985271ce6ca9d871f5b89818b54e42170530e955cb`。S1 500 步分支在检查时仍缺已完成的选择门禁。
- Qwen 基座采用 Native 固定指纹 `ee1727122c0e8f0533199fc284224de93dda7db5362c4485c4ff9be6e2adfaa5`。实际路径、祖先 SHA256 和逐张量核验记入 `parents-verified.json`。

## 运行

`scripts/foundhand_v8.py` 校验 FoundHand 分片和手部点，再导出 SHA 绑定的 Contact Hand manifest。原始数据来自 `/data/shangguanrz/LoRA/experiments/hand-prior-lora-foundhand10M/output/foundhand-expanded-20261205T171857Z`。采样用每个 epoch 无放回打乱的顺序，单卡累积 4，从新优化器做 1,337 步，每 100 步保存。训练阶段复用 Contact Hand V3 的全图 Region FM 入口，使用锁定 V8 的模块配置。逐条预检和训练以同一个 CUDA 栅格设备计算手部监督，其他数据校验仍按源清单执行。

```bash
ssh sg
RUN=/data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/native-v8-contact-hand-foundhand-20261205T175225Z
cat "$RUN/stage.txt"
tail -f "$RUN/launch.log"
```

`logs/train.log` 记录更新、梯度和显存峰值。`output/contact-hand-foundhand.pt` 为训练完成的手分支。`output/native-v8-foundhand-hand.pt` 为回装权重，`output/native-v8-verified.json` 记录冻结非手部张量的逐张量核验和严格重建结果。筛选不同序列的少量 FoundHand 留出帧，在 `evaluation/previous/` 与 `evaluation/trained/` 对照迁移前后的手分支。

## 与其他实验的关系

复用 [Native V8 的既有迁移契约](../../src/pose_control/qwen21_full/native_v8/README.md)。FoundHand 的独立 Hand Prior LoRA 有自己的模型、条件缓存和运行目录。
