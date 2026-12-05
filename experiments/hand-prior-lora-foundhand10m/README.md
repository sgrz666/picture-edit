# FoundHand-10M 手部先验 LoRA

用冻结的官方 Qwen-Image-2.1 和新初始化的 Rank/Alpha 16/16 Attention LoRA，学习同一段视频里的手势编辑。推理条件按 `[A RGB, B Pose]` 排列，B GT 的 RGB 进入原生 Flow Matching 监督。

## 数据

sg 的原始配对清单是 `/data/shangguanrz/datasets/hand/pairs/pairs_sdpose.jsonl`，本轮冻结 SHA256 `3ef4884314f69347391e3c327f041355d828f231639fa3f7e5466867dab7a670`。清单共 4,527 对，其中 train 有 HOI4D 4,350 对、WLASL 133 对、EpicKitchenVisor 18 对。HOI4D val 21 对和 WLASL test 5 对保留原 split。数据卡注明 CC BY-NC 4.0。 [FoundHand-10M 数据说明](https://github.com/arthurchen0518/FoundHand#foundhand-10m-dataset)

`scripts/prepare_foundhand.py` 核对同序列同机位、唯一的 SDPose 实例、置信度至少 0.30 的可见腕点及每手至少 8 个关节。A/B 可用的解剖侧一致，每只手至少 80% 的可信点落在该帧手部掩码的 15 像素核膨胀区。沿用 L1 的手部配色，只重绘 B 的手部点。训练按来源和序列交替抽样，留出组通过序列和原始 RGB SHA256 的交叉检查后导出。

## 提示词

- 左手使用 `Edit the left hand gesture in image 1 to match the left hand pose shown in image 2.`
- 右手使用 `Edit the right hand gesture in image 1 to match the right hand pose shown in image 2.`
- 双手使用 `Edit both hand gestures in image 1 to match the corresponding left and right hand poses in image 2.`

每条再加 `Preserve the hand identity, skin appearance, lighting, and background of image 1.`。第 1 张图是 A RGB，第 2 张图是 B Pose。

## 在 sg 运行

首轮用全部通过质检的 train 配对，做 1,000 次更新，每 100 步写 checkpoint。512×512、BF16、rank/alpha 16/16、AdamW 1e-4。两张 RTX 6000D 每卡 micro-batch 1，梯度累积 4，等效 batch 8。基座 SHA256 清单为 `12075ae6ef2eed213190c27893db7816893dcc409ba2094a6bd6b8a90db51139`。

```bash
ssh sg
ROOT=/data/shangguanrz/LoRA/experiments/hand-prior-lora-foundhand10M
RUN="$ROOT/output/foundhand-l1-all-$(date -u +%Y%m%dT%H%M%SZ)"
TRAIN_LIMIT=0 MAX_STEPS=1000 CHECKPOINT_STEPS=100 bash "$ROOT/scripts/run_pilot.sh" "$RUN"
```

`data/selected-pairs.jsonl` 记录入选帧、关节源与图像 SHA。`data/summary.json` 记录实际配额。`condition-cache/index.json` 锁定训练分片、基座和条件编码实现。`train/train.log` 记录优化进度，`train/weights/checkpoint-N/` 保存各次权重。复跑选新目录。

训练结束后，运行下面的留出样本对照。官方 Qwen I2I Pipeline 用同一组源 RGB、目标手骨架、提示词和 seed 对比基座与第 1,000 步 LoRA。

```bash
PY=/data/shangguanrz/LoRA/envs/flow-factory-v050/bin/python
CUDA_VISIBLE_DEVICES=2 "$PY" "$RUN/source/l1/verify_smoke.py" \
  --run "$RUN/train" --checkpoint-step 1000 \
  --dataset "$RUN/data/validation" --split validation --index 0 \
  --no-swap --steps 20 --out "$RUN/my-comparison"
```

本地运行 `python -m pytest -q tests/test_foundhand_hand_prior_dataset.py tests/test_qwen21_hand_prior_dataset.py`，核验双图条件顺序、B GT、同机位及留出组契约。

## 与 InterHand LoRA 的关系

复用 [InterHand 手部先验](../qwen21-hand-prior-lora/README.md) 的 L1 训练和导出权重格式。本轮从同一份官方基座训练独立 LoRA，用已筛的 FoundHand 真实帧对补充第一视角手物交互和手语样本。

## 全量无人值守扩训

扩训使用 `pairs_sdpose.jsonl` 的 5,441 对快照，SHA256 `ef5c6f8295077f3c0c9d28df90d1f902bb6d132687daf16fdc8f7b917490c91e`。5,384 个训练候选含 DexYCB 的 10 个 `all` 条目。57 个原始 val/test 候选来自 WLASL、HOI4D 和 FoundHand 版 InterHand。留出按原始序列和 RGB SHA 校验，同时比对本轮和上一轮训练清单。

`scripts/prepare_expanded.py` 只检查 B 的 SDPose 手部骨段，允许腕点被遮住、A/B 可见侧别变化。多实例按参加骨段且落在手掩码内的关节数选目标人。256×256 等原始画布的 RGB、掩码和关节使用统一的 512×512 letterbox。缺少可用 B 骨段的少量帧会截取手部掩码附近的区域，通过项目标准 SDPose 入口再估计并反投影。

`scripts/run_overnight.sh` 在已锁定输入的运行目录依次准备数据、计算缓存、训练、核验权重、出图和评分。从上一轮 `checkpoint-1000/pytorch_lora_weights.safetensors` 初始化 LoRA，SHA256 `65dd3222cbc1ed10270fd4cdcbcba510d33a9832a0a736d41ff33d55cb98eef3`。新优化器使用有效 batch 8，更新数取 `ceil(4 × 实际训练对数 / 8)`。每 100 步落盘一次。

sg 上这轮的目录如下。

```bash
RUN=/data/shangguanrz/LoRA/experiments/hand-prior-lora-foundhand10M/output/foundhand-expanded-20261205T171857Z
cat "$RUN/stage.txt"
tail -f "$RUN/overnight.log"
```

出图覆盖通过对齐的全部官方留出，使用相同的 A RGB、B Pose、提示词、seed 42 和 20 步去噪。`evaluation/report/index.html` 对照 Qwen 基座、上一轮 LoRA 和扩训后 LoRA。复制 `evaluation/` 目录后可在本地打开画廊。`evaluation/scores.json` 分来源记录 SDPose 指标以及可评分样本数。
