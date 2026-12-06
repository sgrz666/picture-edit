# Native Full V9.1 — Identity-Only FaceID 架构 (`src/pose_control/qwen21_full/native_v91`)

## 1. 架构重构目的与新旧 Face 对比

V9 消融实测表明，关闭旧 Face 与 Detail 分支后人脸破坏显著缓解，根因在于旧 Face 分支将目标几何、五官坐标、表情、下颌姿态、浅层 DINO 纹理与 VAE 细节全部经 `4096 -> 512` 窄通道强注入到 Block 输出，与 Body / PoseLink 及 Qwen 自身人脸生成发生冲突。

Native V9.1 完整继承 V9 的 Body、PoseLink、Interaction、Contact Hand V3、DenoiseControlCoordinator 以及 Source Bank / Canvas / Person Ownership 契约，彻底退役旧 Face/Detail 分支，替换为 Identity-Only 的 **Native FaceID Adapter（NFI）**：

| 维度 | 旧 Native V8 / V9 Face 分支（V9.1 中永久退役） | 新 Native V9.1 FaceID 分支（NFI） |
|---|---|---|
| 控制目标 | 复现目标五官坐标、表情、下颌姿态 + 浅层纹理 + VAE 细节 | **仅保持 Source 人物身份**；头姿归 Body/PoseLink，表情/光影/肤质归 Qwen |
| 输入特征 | Target Landmark Heatmap、Jaw/Expression、DINO Texture、VAE Detail Bridge | 冻结 GlintR100 **Source-Only** Global(512) + Penultimate(49×512)（禁读 Target RGB/Landmark） |
| 注入位置与宽度 | Qwen Block 输出后经 `4096 -> 512` 压缩查询控制 | Qwen Attention 内部 **Pre-RoPE Query 原生全宽（`H=32, D=128`）**，与 Contact Hand V3 并行叠加 |
| 多人隔离 | 局部区域混合调制 | Resampler 按 `B*P` 独立重采样 + Attention 稀疏逐人 Gather/Scatter + 重叠模糊衰减 |
| 初始行为 | 训练后权重，未针对身份解耦 | Low-Rank `up` 严格零初始化，`faceid_strength=0` 或初始权重下与无旧 Face 的 V9 逐 bit 一致 |
| 兼容边界 | 保留 `native_v8` / `native_v9` 独立入口不破坏既有实验 | V9.1 强制 `face=False, detail=False, hand=False`，禁止新旧 Face 同时激活 |

## 2. 目录结构与仓级入口

| 路径 | 说明 |
|---|---|
| `src/pose_control/qwen21_full/native_v91/contracts.py` | `ControlConfigV91` 预设（`v91_default`、`v91_zero_faceid`、`v91_e0_compat`、`v91_hand_spatial`）、退役前缀常量 |
| `src/pose_control/qwen21_full/native_v91/coordinator.py` | `DenoiseControlCoordinatorV91`：真实归一化 `sigma` 调度、`face_id` 分段曲线、`beta_face` 默认关闭且 `face_id==0` 强制关闭、独立 Attention 空间 `apply_faceid_attention_cap` |
| `src/pose_control/qwen21_full/native_v91/conditions.py` | `prepare_faceid_condition`：支持 2/4/5-ref 与独立双源 Source Bank，校验 `driver_rgb_sha256` 永不进入身份特征 |
| `src/pose_control/qwen21_full/native_v91/runtime.py` | `NativeFullRuntimeV91`：退役 5 个旧模块、`from_v8_or_v9_checkpoint()` 逐张量验证迁移、`from_checkpoint()` 严格重建、`set_trainability('frozen'\|'faceid-only'\|'faceid-heads')` |
| `src/pose_control/qwen21_full/native_v91/integration.py` | `NativeV91BlockMixin`（含快照/恢复 Hand 状态的 FaceID ON/OFF Block-Output 探针）、`NativeV91TransformerMixin`（统一非重入 Gradient Checkpointing）、`install_native_full_v91`、`bind_native_full_v91` |
| `configs/native_v91_faceid.json` | 生产默认配置与全部阶段二消融开关清单 |
| `scripts/data/migrate_qwen21_native_full_v91.py` | V8/V9 → V9.1 原子迁移、SHA256 锁定、严格回读与 JSON 迁移报告脚本 |
| `scripts/run/run_qwen21_native_full_v91.py` | V9.1 推理 CLI 入口（支持 `--faceid-strength`、`--contact-hand-strength`、`--v91-preset`、`--antelope-dir`、`--faceid-cache-dir`、`--diagnostics`、`--probe-faceid-impact`） |

## 3. 完整数据流、并行注入与 Gradient Checkpointing

1. **条件编码**：
   - `runtime.encode()` 仅编码 Body / PoseLink / Interaction（若 `options.face`/`detail`/`hand` 任一为 `True` 直接报错）。
   - `prepare_hand_condition()` 构建 Contact Hand V3 条件；`prepare_faceid_condition()` 仅从 Source RGB（共享源或 5-ref 独立双源 Bank）构建 `FaceIDCondition`。
2. **Attention 层内并行注入（零钩子冲突）**：
   - `install_native_full_v91()` 为 Contact Hand V3 与 Native FaceID 安装**唯一一组** `UnifiedAttentionCapture` 钩子：
     - `attn.norm_q` 前向钩子只捕获一次 Post-QK-Norm、Pre-RoPE Query `[B, N, 32, 128]`，并行分发给 Contact Hand（施加局部几何 RoPE）与 FaceID（直接使用 Pre-RoPE Query）。
     - `attn` 前向钩子在原始输出后并行叠加 `H_native + ΔH_hand + ΔH_faceid`，两者互不读取对方当层残差，且不修改 `block.attn.processor`。
   - **Block-Output Impact Probe**：开启 `FaceIDDiagnostics(probe_faceid_block_impact=True)` 时，探针在重放 `FaceID OFF` 块前会深拷快照并恢复 `hand_exec.state` 与 `v9_exec` 状态，确保 Contact Hand V3 跨层记忆与最终输出逐 bit 不变；Attention 空间与 Block-Output 空间 RMS 严格分表记录。
3. **非重入 Gradient Checkpointing**：
   - `NativeV91TransformerMixin._native_checkpoint_block` 将 `(id_tokens, id_summary, shared_k, shared_v)` 与 Hand 状态显式作为 `torch.utils.checkpoint(..., use_reentrant=False)` 张量参数透传，保证重算时梯度无损回传至 `IdentityResampler`、`k_proj/v_proj`、`output_heads`、`semantic_gate`、`contact_hand_adapter` 与 `poselink`。

## 4. 默认调度与协调策略（`v91_default`）

- **Body**：`[(0.0, 1.0), (0.45, 1.0), (0.75, 0.55), (1.0, 0.20)]`（沿用 V9 E1 后期衰减）
- **PoseLink**：`[(0.0, 1.0), (0.40, 1.0), (0.70, 0.45), (1.0, 0.15)]`（沿用 V9 E1 后期衰减）
- **Contact Hand V3**：外部乘子保持恒定 `1.0`，内部 `TypedDenoiseGate` 原样保留
- **FaceID (`face_id`)**：`[(0.00, 0.20), (0.25, 0.60), (0.50, 1.00), (0.75, 1.00), (1.00, 0.80)]`（由真实归一化 `sigma` 计算 `progress = 1 - sigma`）
- **空间让权 `beta_face`**：默认关闭（`0.0`）；即便自定义配置开启，在 `face_id` 乘子为 `0` 时仍强制置零
- **残差上限 `face_id_residual_cap`**：默认关闭（`None`）；独立作用于 Attention 空间，绝不复用旧 Face 的 `0.035` Block 空间阈值

## 5. 实测权重迁移与参数统计（2026-12-06，`sg` 实跑验证）

由 V8 锁定权重迁移生成的 V9.1 初始化产物已落盘并通过 `NativeFullRuntimeV91.from_checkpoint()` 严格逐张量回读校验：

- **父权重（V8）**：`/data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/native-v8-contact-hand-foundhand-20261205T175225Z/output/native-v8-foundhand-hand.pt`
  - SHA256：`c566d302a44697b838a60f24b2f1ba7fd7575700c4f0d94abd921e00a3999277`
  - Qwen Base SHA256：`ee1727122c0e8f0533199fc284224de93dda7db5362c4485c4ff9be6e2adfaa5`
- **V9.1 初始化权重**：`/data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/native-v91-faceid-init-20261206/native-v91-faceid-init.pt`
  - SHA256：`af65c2c20bcd3942845692c6591f8d1bc88f7b33e191e3907071012c20b54633`（磁盘大小 `1,234.01 MB`，FP32）
  - 迁移报告：`/data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/native-v91-faceid-init-20261206/native-v91-migration-report.json`
- **逐张量核对统计**：
  - 继承张量：**972 个**（`250,948,832` 可学习参数 / `250,948,880` 总元素，含 Body、PoseLink、Interaction、Strength、Contact Hand V3，与父权重逐 bit 相等）
  - 退役旧 Face/Detail 张量：**245 个**（`63,171,024` 参数，零残留）
  - 新增 FaceID 张量：**98 个**（`72,398,851` 参数 / `72.40 M`，全部有限且 8 个 Low-Rank `up.weight` 严格全零）
  - V9.1 总参数量：**323,347,683（323.35 M）**；`optimizer_inherited=False`、`rng_inherited=False`、`legacy_face_active=False`、`training_started=False`

## 6. 工程验收结果与当前边界

- **环境冲突修复**：已在远端 `/home/shangguanrz/nihaochen/envs/qwen21` 解决 `huggingface-hub 2.5.0` 与 `diffusers 0.41.0.dev0` / `transformers 5.17.0` 版本冲突（降级至 `huggingface-hub==1.33.0`），`qwen21` 与 `sdpose` 两个环境均可零 `PYTHONPATH` 绕过干净导入。
- **全量自动化测试通过**：
  - 本地 Windows：`pytest -q tests/test_native_faceid.py tests/test_native_v91.py tests/test_native_v9.py tests/test_native_v8.py tests/test_contact_hand_adapter.py` → **57 passed, 0 failed**
  - 远端 `sg`（`qwen21` 环境，无 `PYTHONPATH` 绕过）：同命令 + `py_compile` → **57 passed, 0 failed（55.59s）**
  - 完整覆盖全部 11 项工程验收标准：零强度与 V9 逐 bit 一致、零初始化精确为 0、非零头仅修改正确 Target ROI、替换 ID Bank A 不影响 Person B 当层直接残差、单人/双人/独立双源/2-4-5 ref、缺脸/空 ROI/全遮挡/非方画布零 NaN 零泄漏、Hand+FaceID 并行精确可加性与探针状态隔离、非重入 Gradient Checkpointing 前反向逐张量一致、`faceid-only` 冻结隔离与旧 Face 禁用、V8→V9.1 迁移与严格回读、以及全部 V8/V9/Contact Hand 回归测试。
- **阶段边界与待办**：本阶段严格未修改 SFT/RL Loss、未启动任何训练、未执行生成质量消融实验。阶段二可直接在 `native-v91-faceid-init.pt` 上使用 `profile='faceid-only'` / `'faceid-heads'` 及 `configs/native_v91_faceid.json` 消融开关开展训练与对比评测。
