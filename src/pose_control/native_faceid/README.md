# Native FaceID Adapter (`src/pose_control/native_faceid`)

## 1. 模块目的

`native_faceid` 是为 Qwen-Image-2.1 设计的 **Identity-Only Face Adapter（NFI）**。它只负责在目标人脸区域内保持 Source 人物的身份特征，不再输入 Target Landmark、Target 表情、下颌姿态、DINO 浅层纹理或 VAE 细节桥接。头部位置与朝向继续由 Body / PoseLink 控制，面部表情、皮肤细节与光照交由 Qwen 基座自主生成。

## 2. 目录结构与文件说明

| 文件 | 职责 |
|---|---|
| `contracts.py` | 强校验配置与数据契约：`FaceIDConfig`、`SourceFaceFeatures`、`FaceIDRouting`、`FaceIDCondition`、`PreparedFaceIDMemory` |
| `encoder.py` | 冻结多级身份编码器 `FrozenMultiLevelFaceIDEncoder`（AntelopeV2 SCRFD-10G + GlintR100 内存双输出）与带 SHA256 校验的离线缓存 `FaceIDFeatureCache` |
| `resampler.py` | `IdentityResampler`：4 层 16 头 1024 维 Perceiver，逐人独立重采样 `[B, P, 32, 1024]`（按 `B*P` 展平，零跨人注意力） |
| `routing.py` | `build_faceid_routing_from_native` / `build_faceid_routing_from_masks`：真实 `(th, tw)` 网格上分离 `visibility`、`ownership`、`ambiguity_attenuation`，避免遮挡双重计数 |
| `attention.py` | `NativeFaceIDAttention`、`SemanticActivationGate`、`LowRankResidualHead`：原生宽度 `H=32, D=128` 稀疏逐人 Gather → SDPA → Scatter Add 注入 |
| `runtime.py` | `NativeFaceIDAdapter`：串联 `prepare()`、`forward_attention()` 与 `parameter_report()` |
| `integration.py` | **Unified Native Attention Capture**（`UnifiedAttentionCapture`、`attach_unified_attention_hooks`）以及独立安装/绑定入口 `install_faceid_adapter`、`bind_faceid_condition` |
| `diagnostics.py` | `FaceIDDiagnostics`：严格区分 `space='qwen_attention_output'` 与 `space='qwen_block_output'`，记录逐人质量/覆盖率/门控均值与 A/B 越界审计 |

## 3. 核心数据流与张量维度

1. **Frozen Multi-level Identity Encoder（只读 Source RGB）**
   - 流程：`Source RGB -> Person-bound SCRFD-10G -> 112x112 ArcFace Alignment -> Frozen GlintR100 (in-memory dual output)`。
   - 不修改磁盘 `glintr100.onnx`（SHA256 `4ab1d6435d639628a6f3e5008dd4f929edf4c4124b1a7169e1048f9fef534cdf`），在内存中将 `Flatten_252` 之前的 `BatchNormalization_251` 输出节点 `'1330'` 加入 `graph.output`，与最终输出节点 `'1333'` 同步读取：
     - `global_id`: `[B, P, 512]`（L2 归一化）
     - `local_features`: `[B, P, 49, 512]`（`512x7x7` 展平并逐 token 归一化）
     - `valid`: `[B, P]` bool，`quality`: `[B, P]` float32 ∈ `[0, 1]`
   - **严格人物绑定**：双人场景禁止缺省选择最大脸（缺 `person_box_px` 直接抛异常）；人脸检测失败显式记 `valid=False`，禁止借用另一人的脸。
   - **实测验证（2026-12-06，`sg`）**：在真实双人 1080×1440 图 `pair_089_698ede2e` 上检测到 2 张脸，提取 `[512]`（norm=1.0）+ `[49, 512]`（token norm=1.0，quality=0.8369），`FaceIDFeatureCache` 读写一致，磁盘 ONNX SHA256 零变化。

2. **IdentityResampler**
   - 输入：`global_id [B, P, 512]`、`local_features [B, P, 49, 512]`、`valid [B, P]`。
   - 机制：Global ID 通过 AdaLN 风格调制 32 个可学习查询，同时投影为 4 个全局身份上下文 token，与 49 个局部特征 token 拼接为 53 个 context token，经 4 层 16 头 1024 维 Perceiver 交互后输出 `id_tokens [B, P, 32, 1024]` 及 `id_summary [B, P, 1024]`。
   - 隔离保证：内部严格展平为 `B*P` 独立样本，Person A 改动时 Person B 输出逐 bit 不变。

3. **Person-Bound Sparse Native Attention（注入 Qwen Attention 内部）**
   - 捕获点：`block.attn.norm_q` 输出（**Post-QK-Norm、Pre-RoPE**，shape `[B, N, 32, 128]`，仅切片目标图像最后 `th*tw` 个 token，不触碰参考图与文本 token）。
   - K/V 投影：默认跨 8 层共享 `k_proj / v_proj`（`1024 -> 4096`）与头级 `RMSNorm(128)`，不施加 2D RoPE，输出 `[B, P, 32, 32, 128]`。
   - 稀疏逐人路由：对每个 `valid=True` 且 `quality>0` 的人物 `p`，仅 Gather `person_weights[b, p] > 0` 的 `R_p` 个目标 token 做独立 SDPA，乘以：
     - `g_sem = SemanticActivationGate(Q_summary, ID_summary, sigma, layer_emb)`（默认偏置初始化 `2.5`，初值约 `0.924`，末尾线性层权重 `std=1e-3` 保证首步梯度贯通）
     - `person_weights = visibility * ownership * ambiguity_attenuation`
     - `quality * strength`
   - 残差投影：`LowRankResidualHead`（`4096 -> 64 -> 4096`，`down` 标准正态初始化，`up` 严格全零初始化），保证初始残差精确为 `0` 且第 1 步即有非零梯度。
   - 并行融合：通过 `UnifiedAttentionCapture` 与 Contact Hand V3 共享同一组 `attn.norm_q` 与 `attn` 钩子，在同一层按 `H_out = H_native + ΔH_hand + ΔH_faceid` 并行叠加，不修改 `attn.processor`，不互相读取对方当层残差。

## 4. 默认超参数与生产参数量（`base_width=4096, base_heads=32`）

| 子模块 | 关键配置 | 张量数 | 参数量 |
|---|---|---:|---:|
| `IdentityResampler` | `depth=4, heads=16, width=1024, T=32, global_ctx=4` | 67 | 59,319,296 (59.32 M) |
| `K/V Projection & RMSNorm` | `share_kv_across_layers=True`, `RMSNorm(128)` | 4 | 8,388,864 (8.39 M) |
| `LowRankResidualHead × 8` | `layers=(3,7,11,15,19,23,27,31), rank=64` | 16 | 4,194,304 (4.19 M) |
| `SemanticActivationGate` | `enabled=True, hidden=256, init_bias=2.5` | 11 | 496,387 (0.50 M) |
| **NativeFaceIDAdapter 合计** | — | **98** | **72,398,851 (72.40 M)** |

## 5. 参考开源项目与论文溯源

| 来源 | 版本 / Commit SHA | 查阅文件 / 章节 | 许可证 | 实际借鉴内容 | 明确未迁移部分 |
|---|---|---|---|---|---|
| [PuLID](https://github.com/ToTheBeginning/PuLID) | `1aa2fc7df4bf51080df39f355f9abdc1cbfefbaa` | `pulid/encoders_transformer.py`、`pulid/pipeline_flux.py`、`flux/model.py` | Apache-2.0 | 多特征身份编码、Perceiver Resampler 结构、层间独立身份交叉注意力思想 | 未迁移 FLUX Query 投影、权重、EVA-CLIP 注入及层数设定 |
| [UniPortrait](https://github.com/junjiehe96/UniPortrait) | `a4deff2b48e3f67c8466905f27b5a662fc9e912e` | `uniportrait/resampler.py`、`uniportrait/uniportrait_pipeline.py`、`uniportrait/uniportrait_attention_processor.py` | Apache-2.0 | 倒数层 `512×7×7 -> 49×512` 空间身份特征表达、可控多特征融合与多人路由思想 | 第一版不引入浅层纹理复制与 LoRA IP-Attn Processor |
| [DynamicID](https://github.com/ByteCat-bot/DynamicID) | `6ab0e52d0a3355b86b4f1c46d6edae3ae6bf6b4d` | `attention.py`、`model.py` | **无 LICENSE 文件（许可证不明确）** | **仅参考算法思想**：Query 级语义激活门控概念，完全独立干净实现 | 未复用任何代码、LoRA Processor、全局 min-max 归一化、采样步计数器、固定 bbox 或 IMR |
| [AnyPhoto](https://arxiv.org/html/2603.14770v1) | arXiv `2603.14770v1` (2026-03-16) | §3.3 Identity-Adaptive Modulation、§3.4 Identity-Isolated Attention | arXiv 论文许可 | 多人身份隔离与零跨人注意力交互原则 | 未引入 Location Canvas、DiT 全量调制或额外 LoRA |
| [EditedID](https://github.com/NDYBSNDY/EditedID) | `9670b5cbd9b7eedf59614929e59d4bd64e84b0bf` | README 与设计原则 | MIT | 防止跨源身份污染与选择性特征融合原则 | 未引入 DDIM Inversion 或额外去噪链路 |

## 6. 独立消融开关

在 `FaceIDConfig`（及 `configs/native_v91_faceid.json`）中，以下维度均可独立开关，便于阶段二消融：
- `share_kv_across_layers`: `True`（跨层共享 K/V）vs `False`（逐层独立 K/V）
- `semantic_gate_enabled`: `True` vs `False`（关闭语义门控，退化为恒等 1.0）
- `layers`: 默认 `(3, 7, 11, 15, 19, 23, 27, 31)`，可配置任意严格递增的 Qwen 层集合
- `mask_feather_kernel`: `1 | 3 | 5`（2D 边界羽化核大小）
- `ambiguity_threshold`: `(0.5, 1.0]`（双人重叠模糊衰减阈值）

## 7. 测试验证

运行 `pytest -q tests/test_native_faceid.py`（本地与 `sg` 远端 `qwen21` 环境均 **10/10 通过**），覆盖契约序列化、双人禁止最大脸回退、缓存 SHA256 校验、Resampler 逐人隔离、Low-Rank 零初始化与首步梯度、SemanticActivationGate 开关、非方画布遮挡无双重计数、共享/独立 K/V 隔离、以及独立安装与双空间诊断分离。
