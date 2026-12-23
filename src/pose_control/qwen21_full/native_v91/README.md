# Native Full V9.1 / V9.1.1 — Identity-Only FaceID 架构 (`src/pose_control/qwen21_full/native_v91`)

## 当前注入方式

V9.1 和 V9.1.1 默认使用 `condition_only_v1`。Body、PoseLink 和 Interaction 在 block 输出处相加，Contact Hand 和 FaceID 在 attention 输出处相加。残差由条件、层号、sigma 和控制配置决定。Qwen 输入只用于核对形状、设备和目标位置，控制器不取 Qwen 隐状态、Q/K/V 或输出特征做查询、门控、限幅或统计。

训练、RL 回放和推理继续使用 `install_native_full_v91` 和 `bind_native_full_v91`。`--diagnostics` 记录残差绝对 RMS，旧的 `--probe-faceid-impact` 已停用。消融回调的第五个参数固定为 `None`。旧 checkpoint 缺少残差来源标记时，加载器会告警并按静态方式运行。旧的相对限幅阈值需要重新校准。

在仓库根目录运行 `python -m pytest -q tests/test_native_v91_static.py`。测试固定条件和 sigma，替换图像与文本输入，逐层对比五路写入和诊断，并检查残差到两路输入的梯度。

## 1. 架构重构目的与演进边界

V9 消融实测表明关闭旧 Face 与 Detail 分支后人脸破坏显著缓解。Native V9.1 彻底退役旧 Face Geometry / Landmark / Jaw / DINO Texture / VAE Detail Bridge 分支，替换为 Identity-Only 的 **Native FaceID Adapter（NFI）**；**Native V9.1.1** 在保留原有 Body、PoseLink、Interaction、Contact Hand V3、GlintR100、Identity Resampler、Native-width Attention 及 V9.1 Coordinator 主体的前提下，完成 P0 正确性修复与 P1/P2 模块化完善。

### 三类变更明确区分

1. **已修复的工程正确性问题（P0 + 批处理契约）**
   - 同 Source 双人 ROI 重叠时由逐人贪心改为**联合一对一 Hungarian Matching**（`assign_person_bound_detections`），允许 `unmatched`，禁止重复选脸与低质量强配，满足排列置换不变性。
   - 缓存升级为 `native_faceid_feature_cache_v2`，键纳入 `source_person_index`、`roi_fingerprint`、`matching_version`、`detector_config_sha256`、`quality_mode`，彻底杜绝旧缓存绕过新绑定逻辑。
   - 空间路由重构为像素空间联合 `Support = FaceRegion ∩ VisibleRegion ∩ ResolvedPersonOwnership ∩ ValidCanvas` 单次池化 + **Support-Constrained Inner Feather**，彻底消除向外泄漏与小脸面积平方衰减，明确解决冲突不混脸并保护单 Token 小脸。
   - `prepare_faceid_condition()` 拆分单样本 `prepare_single_faceid_condition()` 与批量 `collate_faceid_conditions()`，多样本 `B>1` 禁止静默丢弃 `batch[1:]`。
   - `NativeFullRuntimeV91.from_checkpoint()` 同时严格兼容历史 V9.1（`native_faceid_v1`）与新 V9.1.1（`native_faceid_v1_1`）checkpoint。

2. **新增但尚未验证生成有效性的架构机制（P1，仅完成工程正确性验证）**
   - `SemanticActivationGate` 新增 `native_lowrank` 模式（`4096 -> 64 -> 256`）替代 32 Head 直接均值。
   - 独立模块化 `InterpretableFaceQualityEstimator`（6 项细分指标，已验证 GlintR100 归一化前范数随模糊/低清/暗图单调下降），提供 `composite` 质量模式。
   - `per_person_roi_rms` 逐人独立残差限幅（在 Scatter Add 前按每人残差的绝对 RMS 独立计算，A 限幅不影响 B）。

3. **保留的实验候选配置（P2 与对照开关，待阶段二消融）**
   - Identity Resampler 容量档位：`full`（默认 `1024/4/16/32`，72.64 M）、`medium`（`768/3/12/24`，37.75 M）、`lite`（`512/2/8/16`，17.94 M）。
   - `semantic_query_mode`：`native_lowrank`（默认） / `head_mean`（V9.1 对照） / `disabled`。
   - `quality_mode`：`detector_only`（默认） / `composite`（待校准候选）。
   - `face_id_residual_cap`：默认 `null`（关闭）；开启时可切 `per_person_roi_rms`（默认） / `joint_roi_rms`（对照）。

## 2. 目录结构与仓级入口

| 路径 | 说明 |
|---|---|
| `src/pose_control/qwen21_full/native_v91/contracts.py` | `ControlConfigV91`（新增 `face_id_cap_mode='per_person_roi_rms'\|'joint_roi_rms'`）及 4 个预设 |
| `src/pose_control/qwen21_full/native_v91/coordinator.py` | `DenoiseControlCoordinatorV91`：真实 `sigma` 调度、`faceid_cap_spec()` 与 `joint_roi_rms` 对照限幅 |
| `src/pose_control/qwen21_full/native_v91/conditions.py` | `prepare_single_faceid_condition`（按共享 Source 分组联合匹配 + V2 缓存）与支持 `B>=1` 的 `prepare_faceid_condition` |
| `src/pose_control/qwen21_full/native_v91/runtime.py` | `NativeFullRuntimeV91`：`from_v8_or_v9_checkpoint()`、`from_v91_checkpoint()`（4 类显式张量台账，零 `strict=False`）、`from_checkpoint()`（严格支持 V9.1 & V9.1.1） |
| `src/pose_control/qwen21_full/native_v91/integration.py` | `NativeV91BlockMixin`、`NativeV91TransformerMixin`（支持 `per_person_roi_rms` 透传、Hand 和 FaceID 静态写入、非重入 Gradient Checkpointing） |
| `configs/native_v91_faceid.json` | 保留的 V9.1 原始配置（`head_mean`，不破坏旧入口） |
| `configs/native_v911_faceid.json` | V9.1.1 生产默认配置（`native_lowrank`、Full/Medium/Lite 预设与完整消融开关清单） |
| `scripts/data/migrate_qwen21_native_full_v91.py` | V8/V9 → V9.1 迁移脚本（原样保留） |
| `scripts/data/migrate_qwen21_native_full_v911.py` | V9.1（或 V8/V9）→ V9.1.1 原子迁移、严格回读与 JSON 报告脚本（支持 `--resampler-preset`） |
| `scripts/run/run_qwen21_native_full_v91.py` | 兼容 V9.1 与 V9.1.1 checkpoint 的推理 CLI 入口 |

## 3. 实测权重迁移与参数统计（2026-12-06，`sg` 实跑验证）

### 3.1 V8 → V9.1 基线初始化产物（保留）
- **父权重（V8）**：`/data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/native-v8-contact-hand-foundhand-20261205T175225Z/output/native-v8-foundhand-hand.pt`（SHA256 `c566d302a44697b838a60f24b2f1ba7fd7575700c4f0d94abd921e00a3999277`）
- **V9.1 产物**：`/data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/native-v91-faceid-init-20261206/native-v91-faceid-init.pt`（SHA256 `af65c2c20bcd3942845692c6591f8d1bc88f7b33e191e3907071012c20b54633`，`1,234.01 MB`，`323.348 M` 参数）

### 3.2 V9.1 → V9.1.1 严格增量迁移产物（新增）
- **父权重（V9.1）**：`/data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/native-v91-faceid-init-20261206/native-v91-faceid-init.pt`（SHA256 `af65c2c20bcd3942845692c6591f8d1bc88f7b33e191e3907071012c20b54633`）
- **V9.1.1 产物**：`/data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/native-v911-faceid-init-20261206/native-v911-faceid-init.pt`
  - SHA256：`0dcd568952e10ca56388d576574190e77f41573bf34c9955210948d72ceed7c6`（磁盘大小 `1,234.95 MB`，FP32）
  - 迁移报告：`/data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/native-v911-faceid-init-20261206/native-v911-migration-report.json`
- **逐张量核对统计**：
  - **继承张量**：**1,068 个**（`323,314,707` 元素 = 全部 972 个 V8 继承张量 + 全部 96 个未变动 FaceID 张量，与父权重逐 bit 相等）
  - **新增张量**：**4 个**（`278,848` 参数：`semantic_gate.q_down.{weight,bias}`、`semantic_gate.q_up.{weight,bias}`）
  - **退役张量**：**2 个**（`33,024` 参数：`semantic_gate.q_proj.{weight,bias}`）
  - **替换张量**：`0 个`；`strict_readback=True`、`zero_init_output_heads_verified=True`、`optimizer_inherited=False`、`rng_inherited=False`、`legacy_face_active=False`、`training_started=False`
  - **V9.1.1 总参数量**：**323,593,507（323.594 M）**（其中 `NativeFaceIDAdapter` `72.645 M`，净增 `+0.246 M`）

## 4. 工程验收结果与当前边界

- **自动化测试（本地 + 远端全通过）**：
  - 远端 `sg`（`/home/shangguanrz/nihaochen/envs/qwen21/bin/python -m pytest -q tests/test_native_v911.py tests/test_native_faceid.py tests/test_native_v91.py tests/test_native_v9.py tests/test_native_v8.py tests/test_contact_hand_adapter.py`，含 `py_compile`，无 `PYTHONPATH` 绕过）：**73 passed, 0 failed（91.51s）**（16 项新增 V9.1.1 验收测试 + 全部 57 项 V9.1 / V9 / V8 / Contact Hand 回归测试）。
  - 本地 Windows：`tests/test_native_v911.py`、`tests/test_native_faceid.py`、`tests/test_native_v91.py` 全部通过（39/39）。
- **真实 AntelopeV2 联合匹配与质量分解实测（`sg`）**：双人图 `pair_089_698ede2e` 联合一对一匹配 `detection_index=[0, 1]`、`matching_confidence=[0.9674, 0.9589]`、`detector_only=[0.8369, 0.7947]`、`composite=[0.9264, 0.9411]`，`glintr100.onnx` 磁盘零改动。
- **本轮边界**：严格未恢复旧 Face Geometry/DINO/Detail，未修改 Body/PoseLink/Interaction/Hand 权重，未修改 SFT/RL Loss，未启动训练或生成质量消融实验。
