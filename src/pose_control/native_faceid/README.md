# Native FaceID Adapter (`src/pose_control/native_faceid`, V9.1.1)

## 1. 模块目的

`native_faceid` 是为 Qwen-Image-2.1 设计的 **Identity-Only Face Adapter（NFI）**。它仅在目标人脸合法区域内保持 Source 人物的身份特征，不输入 Target Landmark、Target 表情、下颌姿态、DINO 浅层纹理或 VAE 细节桥接。头部位置与朝向由 Body / PoseLink 控制，面部表情、皮肤细节与光照由 Qwen 基座自主生成。

## 2. 目录结构与文件说明

| 文件 | 职责 |
|---|---|
| `contracts.py` | `FaceIDConfig`（含 `RESAMPLER_PRESETS` Full/Medium/Lite、`SEMANTIC_QUERY_MODES`、`QUALITY_MODES`）、`SourceFaceFeatures`、`FaceIDRouting`、`FaceIDCondition`、`PreparedFaceIDMemory` 及 `collate_faceid_conditions()` |
| `encoder.py` | `FrozenMultiLevelFaceIDEncoder`（AntelopeV2 SCRFD-10G + GlintR100 内存双输出）、联合一对一匈牙利匹配 `assign_person_bound_detections()`、`roi_fingerprint()` 与 V2 强溯源缓存 `FaceIDFeatureCache` |
| `quality.py` | 模块化质量估计器 `BaseFaceQualityEstimator` / `InterpretableFaceQualityEstimator`（`detector_only` 默认 + `composite` 候选），记录 6 项细分指标 |
| `resampler.py` | `IdentityResampler`：逐人独立 Perceiver 重采样器（按 `B*P` 展平，零跨人注意力），支持 Full / Medium / Lite 三档容量且 K/V 维度自动适配 |
| `routing.py` | `build_faceid_routing_from_native` / `build_faceid_routing_from_masks`：像素空间先求联合合法 `Support` 再单次池化，配合 Support-Constrained Inner Feather 零外泄 |
| `attention.py` | `NativeFaceIDAttention`、`SemanticActivationGate`（`head_mean` / `native_lowrank` / `disabled`）、`LowRankResidualHead`（`down` 非零、`up` 严格全零），支持 Scatter Add 前逐人独立 RMS 限幅 |
| `runtime.py` | `NativeFaceIDAdapter`：串联 `prepare()`、`forward_attention()` 与 `parameter_report()` |
| `integration.py` | **Unified Native Attention Capture**（`UnifiedAttentionCapture`、`attach_unified_attention_hooks`）与独立安装/绑定入口 `install_faceid_adapter`、`bind_faceid_condition` |
| `diagnostics.py` | `FaceIDDiagnostics`：严格区分 `space='qwen_attention_output'` 与 `space='qwen_block_output'`，记录逐人质量/覆盖率/门控均值、A/B 越界审计与逐人限幅前/后 RMS 及触发率 |

## 3. V9.1.1 核心完善内容

### 3.1 P0 联合一对一人脸匹配与 V2 缓存（工程正确性修复）
- 新增 `assign_person_bound_detections()`：对同一 Source 图内所有有效人物与所有人脸检测框构造综合评分矩阵（Face ROI IoU `0.55` + 归一化中心距 `0.25` + 检测置信度 `0.20`），采用纯 Python/NumPy 精确 Hungarian Matching，显式允许 `unmatched` 哑槽位：
  - 同一检测结果最多绑定 1 个人物，杜绝双人 ROI 重叠时重复选同一张脸；
  - 绝不为了凑齐匹配而接受低置信度/越界候选，匹配失败显式标 `valid=False`；
  - 匹配前按几何坐标规范排序，严格满足输入人物与检测框排列置换不变性；
  - 独立双源按各自 Source 分别匹配。
- `FaceIDFeatureCache` 升级至 `native_faceid_feature_cache_v2`：缓存键强制绑定 `source_sha256`、`person_id`、`source_person_index`、`roi_fingerprint`、`matching_version`、`detector_config_sha256`、`backbone_sha256`、`preprocessing_version`、`quality_mode`，防止 V1 旧缓存或旧 ROI 绕过新绑定逻辑。

### 3.2 P0 Support-Constrained Inner Feather 空间路由（工程正确性修复）
- 在像素空间先构建合法区域 `Support = FaceRegion ∩ VisibleRegion ∩ ResolvedPersonOwnership ∩ ValidCanvas`，再单次 `avg_pool2d` 到真实 `(th, tw)` 网格，消除 V9.1 两个面积覆盖软 Mask 相乘导致的小脸权重平方衰减。
- 双人归属冲突像素采用高置信度胜出（`dominance >= ambiguity_threshold` 独占），无法判断时直接关闭所有人物注入（`0.0`），绝不混合 A/B 身份。
- `_support_constrained_inner_feather()` 仅在 `Support` 内部羽化，背景/遮挡/他方领地严格为 `0.0`；同时对单 Token 小面积人脸显式免疫腐蚀（保留 100% 权重）。

### 3.3 P1 Multi-head Semantic Activation Gate（新增待验证架构机制）
- 新增默认 `semantic_query_mode='native_lowrank'`：`Q_sparse [R, 32, 128] -> Flatten [R, 4096] -> Linear(4096, 64) -> Linear(64, 256)`，避免对 32 个 Head 直接求均值造成响应抵消；不改变主 Attention 的原生 4096 维 Query 与 Qwen 原生 Q/K/V。
- 完整保留 `head_mean`（V9.1 原版）、`native_lowrank`（V9.1.1 默认）、`disabled`（恒等 1.0）三种可切换模式。
- 零初始化特性明确验证：Step 1 时 `LowRankResidualHead.up.weight == 0` 保证残差严格为 0 且梯度流向 `up.weight`；更新 `up.weight` 后 Step 2 全链路（Resampler、K/V、`down/up`、Semantic Gate）均获非零梯度。

### 3.4 P1 模块化 Identity Quality Estimator（默认 `detector_only`，`composite` 为待校准候选）
- 独立 `quality.py` 分项记录 `detection_confidence`、`face_pixel_area`、`area_quality`、`blur_quality`（统一 112×112 对齐图 Laplacian 方差）、`alignment_quality`（温和容忍侧脸，不因侧脸判失效）、`recognition_quality`（仅使用**归一化前**特征范数，严禁传入 L2 归一化后的 1.0 范数）、`matching_confidence`。
- **实测 GlintR100 归一化前范数判别力（2026-12-06，`sg`，锁定 `glintr100.onnx` `4ab1d643...`）**：
  - 真实双人图 `pair_089_698ede2e`：清晰对齐脸 pre-L2 norm `23.41 / 25.87` → 模糊 r=2 `21.64 / 23.91` → 低清 24px `20.39 / 23.42` → 暗图 25% `20.81 / 24.26` → 重模糊 r=5 `14.98 / 16.11`，单调区分图像退化。
  - `composite` 模式采用有界加权组合（拒绝未校准项直接连乘）；默认保持 `detector_only` 待阶段二实验校准。

### 3.5 P1 逐人残差幅度约束（默认关闭，支持对照）
- 新增 `per_person_roi_rms` 模式：在逐人 Scatter Add 之前，基于明确参考空间 `qwen_pre_attention_hidden` 独立计算每人 `ratio_i = RMS(delta_i) / (RMS(h_i) + eps)` 与 `scale_i = min(1, cap / (ratio_i + eps))`，人物 A 限幅绝不改变人物 B 残差。保留 `joint_roi_rms` 作为对照；FaceID Cap 默认关闭（`None`）。

## 4. 生产参数量对比（`base_width=4096, base_heads=32, layers=8, shared_kv=True`）

### 4.1 Identity Resampler 容量配置（`native_lowrank` 门控）

| 档位 | Width | Depth | Heads | ID Tokens | Resampler | K/V & Norm | Low-Rank 头 (×8) | Semantic Gate | **FaceID 合计** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Full（默认）** | 1024 | 4 | 16 | 32 | 59.32 M | 8.39 M | 4.19 M | 0.74 M | **72.645 M** (`72,644,675`) |
| **Medium（候选）** | 768 | 3 | 12 | 24 | 26.59 M | 6.29 M | 4.19 M | 0.68 M | **37.751 M** (`37,750,851`) |
| **Lite（候选）** | 512 | 2 | 8 | 16 | 8.94 M | 4.19 M | 4.19 M | 0.61 M | **17.937 M** (`17,937,475`) |

### 4.2 Semantic Gate 模式参数量（Full Resampler）

| `semantic_query_mode` | Gate 参数量 | FaceID 总参数量 |
|---|---:|---:|
| `head_mean`（V9.1 原版） | `496,387` (0.50 M) | `72,398,851` (72.40 M) |
| `native_lowrank`（V9.1.1 默认，`rank=64`） | `742,211` (0.74 M) | `72,644,675` (72.64 M) |
| `disabled` | `0` | `71,902,464` (71.90 M) |

## 5. 参考开源项目与论文溯源

| 来源 | 版本 / Commit SHA | 查阅文件 / 章节 | 许可证 | 实际借鉴内容 | 明确未迁移部分 |
|---|---|---|---|---|---|
| [PuLID](https://github.com/ToTheBeginning/PuLID) | `1aa2fc7df4bf51080df39f355f9abdc1cbfefbaa` | `pulid/encoders_transformer.py`、`pulid/pipeline_flux.py`、`flux/model.py` | Apache-2.0 | 多特征身份编码、Perceiver Resampler 结构、层间独立身份交叉注意力思想 | 未迁移 FLUX Query 投影、权重、EVA-CLIP 注入及层数设定 |
| [UniPortrait](https://github.com/junjiehe96/UniPortrait) | `a4deff2b48e3f67c8466905f27b5a662fc9e912e` | `uniportrait/resampler.py`、`uniportrait/uniportrait_pipeline.py`、`uniportrait/uniportrait_attention_processor.py` | Apache-2.0 | 倒数层 `512×7×7 -> 49×512` 空间身份特征表达、可控多特征融合与多人路由思想 | 第一版不引入浅层纹理复制与 LoRA IP-Attn Processor |
| [DynamicID](https://github.com/ByteCat-bot/DynamicID) | `6ab0e52d0a3355b86b4f1c46d6edae3ae6bf6b4d` | `attention.py`、`model.py` | **无 LICENSE 文件（许可证不明确）** | **仅参考算法思想**：Query 级语义激活门控概念，完全独立干净实现 | 未复用任何代码、LoRA Processor、全局 min-max 归一化、采样步计数器、固定 bbox 或 IMR |
| [AnyPhoto](https://arxiv.org/html/2603.14770v1) | arXiv `2603.14770v1` (2026-03-16) | §3.3 Identity-Adaptive Modulation、§3.4 Identity-Isolated Attention | arXiv 论文许可 | 多人身份隔离与零跨人注意力交互原则 | 未引入 Location Canvas、DiT 全量调制或额外 LoRA |
| [EditedID](https://github.com/NDYBSNDY/EditedID) | `9670b5cbd9b7eedf59614929e59d4bd64e84b0bf` | README 与设计原则 | MIT | 防止跨源身份污染与选择性特征融合原则 | 未引入 DDIM Inversion 或额外去噪链路 |

## 6. 测试验证

运行 `pytest -q tests/test_native_faceid.py tests/test_native_v911.py`（本地与 `sg` 远端 `qwen21` 均全部通过）：覆盖 V9.1 全部基础契约及 V9.1.1 全部 14 项新增验收标准。
