# Native Full V9 — 统一时序、空间与残差幅度解耦控制架构

V9 在不改动 Native V8（Body、Interaction、PoseLink、Face、Detail Bridge + Contact Hand V3）原有参数与张量拓扑的前提下，引入统一控制层 `DenoiseControlCoordinator` 和标量诊断器 `DiagnosticsV9`，解决 V8 中三套控制机制并行、PoseLink 缺少真实 $\sigma$ 时序衰减以及局部 ROI 残差冲突的问题。

## 核心模块

- [`contracts.py`](contracts.py)：定义 `ControlConfigV9`、`SpatialDecouplingConfigV9`、`ResidualCapConfigV9` 及 6 套消融预设（`e0_baseline` 至 `e5_residual_capped`），支持 JSON 序列化与严格校验。
- [`coordinator.py`](coordinator.py)：
  - **时间解耦（`DenoiseControlCoordinator`）**：使用真实归一化噪声强度 $\sigma \in [0, 1]$（去噪进度 $p = 1 - \sigma$）统一调度 `body`、`interaction`、`poselink`、`face_geometry`、`face_identity`、`face_texture`、`detail` 与外部 `contact_hand`；保留 Contact Hand V3 内部 `TypedDenoiseGate` 不变。提供 `pose_gain`、`hand_gain`、`face_gain`、`interaction_gain` 四个分组总增益。
  - **空间解耦（`pose_spatial_attenuation`）**：基于目标人物可见归属 Face 掩码 $M_f(x)$ 与可见 Hand 支持掩码 $M_h(x)$（非粗矩形框），对 Body 与 PoseLink 施加软边界动态衰减：
    $$\widetilde{M}_{\text{pose}}(x,\sigma) = M_{\text{pose}}(x)\,\operatorname{clamp}\big([1 - \beta_h(\sigma) M_h(x)][1 - \beta_f(\sigma) M_f(x)],\; \text{min\_pose\_retention},\; 1\big)$$
    默认 `min_pose_retention=0.25` 保持手腕/前臂与头颈连续性；双人接触区通过 `preserve_contact_floor=0.50` 保留 PoseLink 接触桥接，且不衰减 `interaction`。
  - **残差幅度约束（`apply_residual_cap`）**：支持 `active_roi_rms`（仅在有效前景/ROI token 上计算 RMS 避免背景稀释）与 `per_token_norm` 两种相对残差上限 $R_b \le \tau_b$，仅截断超过阈值的峰值，不扰动健康步长的方向与幅度。默认阈值已依据 `native-v8-foundhand-hand.pt` 实测分布校准为 `body=0.025, poselink=0.032, face=0.035, contact_hand=2.00`。
- [`diagnostics.py`](diagnostics.py)：`DiagnosticsV9` 继承 `DiagnosticsV62`，无张量滞留、不改变随机数与采样轨迹，记录：
  1. 分分支、分阶段（`early`/`mid`/`late`）、分区域（`global`/`face_roi`/`hand_roi`/`body_only_roi`）的相对残差比 $R_b(l,\sigma)=\operatorname{RMS}(\Delta H_b)/(\operatorname{RMS}(H_l)+\epsilon)$；
  2. 同注入空间（Block 输出）两两残差余弦相似度 $C_{ij}(l,\sigma,\text{roi})$ 与负相关冲突占比；
  3. **固定输入开关对照探针（`probe_hand_block_impact`）**：在 Contact Hand V3 注入层执行同输入 ON/OFF 侧路前向，在 Block 输出空间直接测量 $\Delta H_{\text{hand}\to\text{block}}$ 与 `body`/`poselink` 的同空间余弦相似度及对手部 ROI 内后续 `body` 残差的扰动度。
- [`integration.py`](integration.py)：`install_native_full_v9` 与 `bind_native_full_v9`。`e0_baseline` 预设与 Native V8 逐比特一致（含开启 `DiagnosticsV9` 与手部开关探针时），且支持非重入 Gradient Checkpointing 与 eager 前反向一致。
- [`runtime.py`](runtime.py)：`NativeFullRuntimeV9` 继承 `NativeFullRuntimeV8`，通过 `from_v8_checkpoint` / `from_any_checkpoint` 零权重改动包装既有 V8 checkpoint，并支持严格 V9 checkpoint 重建与推理期 `set_control_config()` 热切换。

## 推理与测试

单例推理入口为 [`scripts/run/run_qwen21_native_full_v9.py`](../../../../scripts/run/run_qwen21_native_full_v9.py)（直接接受既有 V8 或 V9 checkpoint）：

```bash
PY=/home/shangguanrz/nihaochen/envs/qwen21/bin/python
BASE=/data/shangguanrz/pic-edit-models/Qwen-Image-2.1
ROOT=/data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual
CKPT=$ROOT/native-v8-contact-hand-foundhand-20261205T175225Z/output/native-v8-foundhand-hand.pt
MANIFEST=$ROOT/xiaohongshu-dual-sft-20261127-v1/production-parallel-v3/validation.jsonl

PYTHONPATH="$ROOT/native-v8-contact-hand-s0-0FNKtMPu/deps-hub-1.33.0${PYTHONPATH:+:$PYTHONPATH}" \
"$PY" scripts/run/run_qwen21_native_full_v9.py \
  --model "$BASE" --checkpoint "$CKPT" \
  --checkpoint-sha c566d302a44697b838a60f24b2f1ba7fd7575700c4f0d94abd921e00a3999277 \
  --manifest "$MANIFEST" --pair-index 0 --steps 20 --seed 42 \
  --contact-hand-strength 0.25 --v9-preset e4_spatial_decoupled \
  --diagnostics --output /data/shangguanrz/path/to/v9-out
```

单元测试（覆盖 E0 逐比特等价、时序/空间/残差解耦、Gradient Checkpointing 及 V8→V9 严格重载）：

```bash
python -m pytest -q tests/test_native_v9.py tests/test_native_v8.py tests/test_native_v7_integration.py
```

## 与其他实验的关系

- 上游：继承 [`native_v8`](../native_v8/README.md) 全部模块与权重契约，不修改 `native_v5`–`native_v8` 与 `contact_hand_adapter` 原有源码。
- 第一阶段推理消融（E0–E5）与 SDPose-Wholebody + GlintR100 量化评测见 [`experiments/4.two-man/native-v9-decoupled-control-ablation-20261206/README.md`](../../../../experiments/4.two-man/native-v9-decoupled-control-ablation-20261206/README.md)。
