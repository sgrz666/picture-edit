# Native Full V8 与 Contact Hand V3

V8 从 Native V7 继承 Body、Interaction、PoseLink、Face 和 Detail Bridge 的面部路径。Contact Hand V3 在 Qwen Attention 中复用原生 Query 和 RoPE，使用训练权重原有的 8 个注入层 `3, 7, 11, 15, 19, 23, 27, 31`。同一次 DiT 调用的 Hand Memory 跨这些层更新，下一次调用按当前条件重新开始。合并后的安装器冻结 Qwen，并在非重入 Gradient Checkpointing 中同时恢复 Native 条件和 Hand Memory。

旧 `hand_preparer` 和 `hand_controller` 没有迁入 V8。旧手部 Strength 参数保留在权重记录中并归入冻结组，运行时的手部去噪门控由 V3 Typed Gate 决定。`--contact-hand-strength` 控制 V3 总残差，设为 `0` 可运行同条件 Native 对照。S0 权重使用 `frozen`，本轮验证覆盖架构接入与出图。Hand Prior 接口由安装与绑定 API 独立提供。

## 数据

继续使用 Native 的 2／4／5 参考图 manifest。目标手部按 `A-L, A-R, B-L, B-R` 排列。转换器在同一 Canvas 内复用 Hand21，按 SMPL-X 关节顺序转换有效的 FK 旋转，并使用可见归属掩码。V3 的支持区增强后仍受 Native 遮挡和人物归属约束。相机、人物、Canvas、Driver SHA 与尺度都匹配时，复用米制深度和同一可见表面的相机法线。

Source 外观统一从已验证的 RGB 和 Detail 可见掩码裁取。独立双源使用 Source Bank 的目标人物映射。缺少裁片时保留几何路径。可用 `--hand-condition`、`--hand-condition-sha` 和 `--hand-condition-driver-sha` 提供本行的目标几何包，接入 MANO Mesh、深度／法线和已知的部位接触。Mesh 输入口接受与目标相机匹配的原始手网格或 MANO 拟合结果。缺少接触标签时，接触状态保持 Unknown，V3 仍可根据几何邻域构建 Contact Graph。 [Contact Hand 条件格式](../../contact_hand_adapter/README.md)

## 迁移和推理

从仓库根目录执行。迁移需要 Native V7、Contact Hand V3 和实际 Qwen 基座的完整 SHA256。脚本重建输入和输出，并逐张量核对来源，生成新的 checkpoint 和报告。S0 的两个父权重已在 sg 实测。Native 父权重继承 Bilibili 20k 和双人 192 步 V7 新模块。Contact 父权重为通过固定门禁的增强分支 100 步产物，对应强度 `0.25`。500 步 Contact 权重完成了训练及完整性核验，质量门禁仍待完成。

```bash
PY=/home/shangguanrz/nihaochen/envs/qwen21/bin/python
BASE=/data/shangguanrz/pic-edit-models/Qwen-Image-2.1
ROOT=/data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual
V7=$ROOT/native-v7-singlepair-overfit-20261117-v1/initialization/bilibili20k-v7-dual192new.pt
V3=/data/shangguanrz/pic-edit-experiments/contact-hand-adapter-v3-interhand-20261128T075900Z/output/s0-enhanced-fixed-step100.pt

"$PY" scripts/data/migrate_qwen21_native_full_v8.py \
  --native-v7 "$V7" --native-v7-sha 17b23faec7c39c1c8e0b99f4bd05b82bbfe646eb3695a9336459d44796c72331 \
  --contact-hand "$V3" --contact-hand-sha 09412998c70ba2673d6ab7985271ce6ca9d871f5b89818b54e42170530e955cb \
  --base-sha ee1727122c0e8f0533199fc284224de93dda7db5362c4485c4ff9be6e2adfaa5 \
  --output /data/shangguanrz/path/to/new/native-v8.pt --report /data/shangguanrz/path/to/new/migration.json
```

可直接使用 S0 已逐张量核对的 `native-v8-s0-verified.pt`。推理核验 checkpoint 和 Qwen 基座的 SHA，写入 `image.png` 与 `request.json`。加 `--diagnostics` 会另存采样 seed、初始噪声 SHA、去噪时序和 Native 分支诊断。sg 实验目录的 `source-r3/` 提供本轮验证使用的源码快照。

```bash
RUN=$ROOT/native-v8-contact-hand-s0-0FNKtMPu
MANIFEST=$ROOT/xiaohongshu-dual-sft-20261127-v1/production-parallel-v3/validation.jsonl
PYTHONPATH="$RUN/deps-hub-1.33.0${PYTHONPATH:+:$PYTHONPATH}" \
"$PY" scripts/run/run_qwen21_native_full_v8.py \
  --model "$BASE" --checkpoint "$RUN/output/native-v8-s0-verified.pt" \
  --checkpoint-sha b6c83bf33f16c8541c11cd111965cb92652f0746f605911fea94fe49458289c6 \
  --manifest "$MANIFEST" --pair-index 0 --steps 2 --seed 42 --contact-hand-strength 0.25 \
  --diagnostics --output "$RUN/output/my-retest"
```

sg 已有的 `diffusers 0.41.0.dev0` 与 `transformers 5.17.0` 都要求 `huggingface-hub<2`。上面的实验目录提供已验证的 `huggingface-hub 1.33.0`。 [Hugging Face Hub 1.33.0](https://pypi.org/project/huggingface-hub/1.33.0/)

## 接口测试

```bash
python -m pytest -q tests/test_native_v8.py tests/test_native_v7_integration.py tests/test_contact_hand_adapter.py
```

测试使用真实小型 Qwen DiT 检查 2／4／5 参考布局、零手部残差与 V7 一致、有效残差只改变 Target、两次前向和非重入重计算梯度一致。数据测试验证独立双源的裁片顺序、Hand21／FK 旋转、物理表面资格与 checkpoint 重载。

## S0 验证结果

本地相关回归通过 511 项，跳过 4 项。sg 的 V8 专项测试通过 10 项。`report/migration-verified.json` 记录了 978 个 Native 继承张量和 239 个 Contact Hand 张量的严格重建及逐张量核对。

sg 对验证样本 `pair_089_698ede2e` 使用同一 Qwen 基座、V8 权重、四张参考图、初始噪声和 seed 42。Contact 强度 `0` 与 `0.25` 各去噪 2 步，生成两张 576 × 768 PNG，RGB 平均绝对差为 `0.854/255`。图片 SHA 和采样记录见实验目录的 `report/paired-smoke.json`。该项验证推理链路，姿态和接触质量需要固定留出集评测。
