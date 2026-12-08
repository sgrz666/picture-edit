# 小红书双人 V9.1.1 FaceID SFT 与 RL

用同源双人 4Ref 训练双人身份绑定。Body、PoseLink 和 Interaction 从已提交的小红书双人 V7 S3 U3000 迁移，Contact Hand V3 采用 FoundHand 四轮权重。FaceID 从小红书单人验证选出的 U7000 迁入，在双人对上继续 SFT。Qwen-Image-2.1 固定使用原 SHA 和原 4Ref 缓存。

## 实验路径与验收

- 服务器实验根目录为 `/data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/native-v911-xiaohongshu-dual-sft-rl-20261208-v1`。训练、验证、测试固定为 1,074／101／25 对，按视频组隔离。SFT 和 RL 复用经过 SHA 校验的训练与验证条件。
- `initialization/` 保存 V7 与 Contact Hand → V8 → V9.1.1 的迁移记录，以及 FaceID 张量移植和逐张量读回记录。起点是 `native-v911-dual-faceid-warm.pt`，SHA256 `f27f356d27308391b04857634372aa0db1872e1909cbfb5795cb33cada857363`。其中 972 个张量来自双人迁移主干，100 个来自单人 U7000。U7000 是验证优选，单人独立测试的两套身份均值仍低于 FaceID OFF，因此双人验收保留两条配对基线。
- 双人 SFT 只更新 FaceID，预算 1,600 次更新，梯度累积 4，峰值学习率 `2e-5`。全图和逐人有效脸 ROI 使用 FM，每 4 次更新加入一次冻结身份识别器的对齐身份和双人对比监督。固定 25 个验证组、20 步 ODE、相同条件和 seed 对比 FaceID OFF、单人 FaceID 移植起点和双人 SFT。在 200、600、1000、1600 步验证，检查最差人身份、平均身份、绑定、串脸、人数、身体、Hands42 和 Source A 背景指标。
- 原定 SFT → RL 路线读取 `sft/approved.json`。用户随后指定直接 RL，实际运行见下节。

## 直接 RL

固定 25 组留出评测中，SFT U200 的平均身份分为 0.5240，最差人身份分为 0.5100，绑定分为 0.6769。移植起点对应分数为 0.5876、0.5648、0.7218。U200 未通过验收，冻结张量核对又触发了 CPU/CUDA 设备不一致，进程在保存权重前退出。图和评测 JSON 已保留在 `sft/validation/`。

`rl-direct-v1/` 以逐张量验收过的移植起点同时初始化 Policy 和冻结 Reference。显式使用 `--allow-init-sft`，保留初始化阶段记录。先检查数据和 SDE replay，随后计划 600 次 Guarded-GDPO 更新。每组 8 张、每批 2 组，每 25 次更新用同条件 ODE 对比起点，连续两次退化停止。使用 SDPose-Wholebody + YOLO11x、SCRFD + GlintR100 和 SpatialReward `face-hand`。接触标签覆盖为 0，记录不适用。独立 test 25 对用于比较起点与所选 RL 权重。

## 查看进度

修正版真实 GPU 小跑完成 5 次优化，5 次 FaceID 梯度均有限且非零。第 4 步两张脸都进入身份监督，梯度范数 0.333。记录在 `sft-smoke/output-v2/metrics.jsonl` 和 `sft-smoke/output-v2/preflight.json`。

```bash
RUN=/data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/native-v911-xiaohongshu-dual-sft-rl-20261208-v1
tail -f "$RUN/logs/pipeline-v2.log"
tail -n 8 "$RUN/sft/metrics.jsonl"
cat "$RUN/sft/approved.json"
cat "$RUN/rl-direct-v1/pipeline-state.json"
tail -f "$RUN/rl-direct-v1/logs/launcher.log"
```

RL 的数据与权重锁定记录在 `rl-direct-v1/data/pipeline-manifest.json`，逐段日志在 `rl-direct-v1/logs/`，更新数与早停原因在各段输出的 `summary.json`。原 SFT 的三组验证图和对应指标保留在 `sft/validation/`。

训练入口为 `scripts/train/train_qwen21_native_full_v911_dual_faceid.py`，本目录 `scripts/launch.sh` 按批准记录自动接入 RL。服务器 `source-v2/` 固定了本次运行的源码副本和文件 SHA。可在本地执行 `python -m pytest -q tests/test_native_v911_dual_faceid_sft.py` 核查逐人 ROI 权重和最差人身份门禁。历史身份审计曾发现训练和验证存在跨视频的相似人脸，结果按视频隔离口径解读。
