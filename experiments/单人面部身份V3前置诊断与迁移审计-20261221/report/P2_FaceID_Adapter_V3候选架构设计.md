# P2：Face-ID Adapter V3 候选架构设计（待 P0/P1 监工审查后定稿）

> **设计前提与硬红线**：
> 1. 严格冻结 `Qwen-Image-2.1` 主干，保持单人 `single_2ref` 主输入协议；
> 2. 暂不训练 Body / Hand / PoseLink / Interaction，不启动双人或 RL；
> 3. **严禁读取 Qwen 动态 Hidden、原生 Q/K/V 或去噪轨迹特征**，所有条件仅由「源脸 + 目标静态几何 + 层号 + 时间步 $\sigma$」生成，推理期静态身份与几何条件均可一次性预计算；
> 4. 完整保留原 V2 权重与 `src/pose_control/faceid_v2/` 独立入口，V3 落新包 `src/pose_control/faceid_v3/` 与新权重 Schema（`qwen21_single_static_faceid_v3_1`），关闭后严格比特级复现原生 Qwen 基线。

---

## 1. 面向 P0 失效根因的逐项架构对策

| P0/P1 实证根因 | V2 旧设计缺陷 | V3 候选架构对应解法 |
|---|---|---|
| 跨人残差塌缩（`cos=0.98~0.9997`），首层 bias 稀释使 `cos` 从 `-0.09 → +0.76` | `ProjPlusModel` 对 unit-norm `id` 用大 bias Linear + 常规 LN | **无 Bias 尺度放大 ID 投影**（`bias=False` + 显式输入缩放 `s_id = √512` + 零均值 RMSNorm），禁止常量偏置淹没身份方向 |
| 局部 49×512 ArcFace 支路死亡（`<0.003%`）且严格排列不变（`max_abs=3.7e-6`） | 用 ArcFace 末端 7×7 替代独立视觉编码器，且 Resampler 无 2D PE | **引入独立视觉编码器（首选本地已缓存 `DINOv2-Giant` 多层特征，备选 `MetaCLIP ViT-L/14`）** + 显式 **2D 正弦/RoPE 位置编码**，扩边 `1.35×` 彩色源脸裁剪保留眼镜/发型/肤质 |
| 10 维 bbox 坐标缺乏五官语义与遮挡感知（手托腮融脸、侧脸拉扁） | 仅 `xy` 归一化坐标，抛弃了仓内已有的 `NativeLocalConditionV4` | 构造**静态面部几何 Query `Q_face`**，融合 ROI 坐标 + **SDPose 72 点五官语义热图** + 头部朝向/jaw + **像素级可见性与手遮挡深度**（零 Target RGB！） |
| 浅层 `[3,7]` 占 41.9% 残差能量并造成 100% 背景破坏（`bg_l1: 0.034→0.047`） | 全 8 层 `[3..31]` 无差异耦合单路注入、无幅值约束 | **剔除浅层 `[3,7]`**；改为**中层主攻 `R_ID`（`[11,15,19,23]`）+ 深层主攻 `R_Detail`（`[19,23,27,31]`）**双路解耦，附带相对幅值监控 |
| 前 20 步高噪注入造成 100% 背景破坏与手指重影；后 20 步平滑模板磨皮 | 全程 40 步恒定强度 1.00，无时间调度 | **解耦时间步门控 $g^{\text{ID}}_l(\sigma)$（中噪窗峰值）与 $g^{\text{det}}_l(\sigma)$（中低噪窗峰值）**，高噪早期（`σ > 0.80`）平滑归零保护原生布局与遮挡 |

---

## 2. 双编码器设计（Section 2.1）

```text
Source Face RGB
  ├──► [112x112 5点对齐] ──► Frozen GlintR100 (ArcFace) ──► g_id [1, 512] (L2-normed)
  │                             └─► Bias-Free ID Projector (Linear无bias + RMSNorm + MLP)
  │                                   ──► E_id [1, 16, d_model]
  │
  └──► [1.35x扩边彩色对齐, 224x224, BiSeNet软去背景] ──► Frozen DINOv2-Giant (多层[-1,-5,-9])
                                └─► Multi-Scale Projector (借鉴 USO SigLIPMultiFeatProjModel)
                                      + 2D 位置编码 + 源脸5点相对锚定嵌入
                                      ──► V_vis [1, N_vis, d_model]
                                            │
       ┌────────────────────────────────────┴───────────────────────────────────┐
       ▼                                                                        ▼
[ID Bank 分支 (PuLID/IP-Adapter 复用)]                        [Detail Bank 分支 (arXiv:2503.22179 启发)]
ArcFace Queries (16) ──► 2层 PerceiverResampler ◄── V_vis    ArcFace+Part Queries (32) ──► 2层 CrossAttn ◄── V_vis(含2D PE)
  (无大bias shortcut, 控制残差尺度)                            (显式保五官纹理/眼镜/肤色/妆容细节)
       ▼                                                                        ▼
  K_id, V_id  [1, 16, d_model]                                  K_det, V_det [1, 32, d_model]
```

### 2.1 候选双编码器方案筛选（基于 P1 源码审计与服务器本地缓存）

| 候选组合 | 视觉编码器本地状态 | 跨姿态五官对应 | 细节/眼镜/肤质 | 推荐定位 |
|---|---|---|---|---|
| `ArcFace Global`（纯单路） | 已就绪 | 弱 | 差（丢眼镜/肤质） | 仅作消融下界基线 |
| `ArcFace Global + ArcFace Local (V2)` | 已就绪 | 极弱（已证死亡） | 极差 | **已由 P0 证伪，淘汰** |
| **`ArcFace Global + DINOv2-Giant 多层`** | **本地已缓存** (`/data/shangguanrz/models/dinov2-giant`) | **最强**（天然部位语义聚类） | **强**（高分辨 16×16=256 patch） | **主推方案（Route A1）** |
| **`ArcFace Global + MetaCLIP ViT-L/14`** | **本地已缓存** (`vit_large_patch14_clip_224.metaclip_2pt5b`) | 较强 | **强**（图文语义对齐，与原版 IP-Adapter-PlusV2 最接近） | **首选 1v1 对照备选（Route A2）** |
| `ArcFace + 多层视觉 + 商业合规替代 (AdaFace-KPRPE / LVFace)` | 本地已缓存 (`/data/shangguanrz/models/face/`) | 强 | 强 | 远期去 InsightFace 非商约束时无缝替换 ID 侧 |

**关键工程细节**：
- **源脸裁剪策略**：ID 侧继续严格使用 112×112 SCRFD 五点对齐（与 GlintR100 预训练域 100% 一致）；视觉侧使用 **1.35× 扩边对齐至 224×224（保留彩色 RGB！）**，确保完整涵盖细框眼镜外框、眉额、发际线、耳朵与下颌线，并可选用 BiSeNet 对非人头背景乘软掩码置中性灰（避免把源图背景色注入目标脸，但**不做 PuLID 灰度化**以保留真实肤色与妆容）。
- **离线预提取缓存**：冻结编码器（`DINOv2-Giant` 取最后 3 个分散块如 `blocks[39, 31, 23]` 降维或仅存 256×1536 fp16；`MetaCLIP` 取 `hidden_states[-2]` 256×1024 fp16）对 5,631 对源图一次性离线提取落盘至 `/data/shangguanrz/`，训练期零视觉编码器显存开销！
- **上游代码复用边界**：`FacePerceiverResampler` / `PerceiverAttention` 复用自 `third_party/faceid_v2/ip_face.py`（IP-Adapter `62e4af9`），多层特征压缩借鉴 `USO` `SigLIPMultiFeatProjModel`（`6587514a`），`PerceiverAttentionCA` 复用自 `third_party/faceid_v2/pulid.py`（PuLID `1aa2fc7`），仅在 `ProjPlusModel` 入口替换掉造成 bias 稀释的 `Linear(bias=True)` 并在视觉侧注入 2D 正弦位置编码。

---

## 3. 静态面部几何 Query `Q_face` 设计（Section 2.2）

严格遵守“**只允许推理时可获得的静态几何信息，严禁使用 Target RGB 提取任何特征**”。经核验 `src/pose_control/qwen21_full/native_local_condition.py`，仓内 `NativeLocalConditionV4` 在推理阶段已自带全部所需静态字段：

$$Q_{\text{face}} = F_{\text{geo}}\big(P_{xy},\; P_{\text{face\_parts}},\; P_{\text{pose}},\; P_{\text{visibility}},\; P_{\text{depth\_occ}}\big) \in \mathbb{R}^{1 \times N_{\text{sup}} \times d_{\text{model}}}$$

| 输入通道组 | 精确来源（均为 `NativeLocalConditionV4` 推理合法静态字段） | 通道数 | 解决的 P0 痛点 |
|---|---|---:|---|
| 1. ROI 归一化坐标 $P_{xy}$ | 支持格点在目标 `face_boxes` 内的归一化 `(x, y)` + 2 频正弦/余弦编码 | `10` | 保留基础 ROI 空间锚点 |
| 2. 五官语义热图 $P_{\text{face\_parts}}$ | `face_landmarks [1, 2, 72, 3]`（SDPose 72 点）按有效点 `face_point_valid` 聚合成 **7 组高斯热图**（左眼眉、右眼眉、鼻梁鼻尖、上唇/嘴角、下唇/口内、下颌轮廓、面颊中心）+ 每格点到 5 锚点的相对 `(dx, dy)` 向量 | `7 + 10 = 17` | 彻底赋予静态 Query 五官语义（眼对眼、鼻对鼻、嘴对嘴），避免平均脸糊化 |
| 3. 头部朝向与尺度 $P_{\text{pose}}$ | 由目标 `face_landmarks` 静态几何计算的 `(yaw_proxy, pitch_proxy, roll_sin, roll_cos)` + SMPL-X `jaw_pose [3]`（乘 `jaw_valid` 门）+ `log(support / 16)` 面部尺度特征 | `8` | 区分正脸/侧脸/仰头/低头与大脸/小脸（解决 `pair_1247` 侧脸拉扁与 `pair_469` 仰头错位） |
| 4. 可见性与遮挡深度 $P_{\text{visibility}}, P_{\text{depth\_occ}}$ | 池化至 token 网格的 `visibility`（人脸像素可见率）+ `unoccluded_ratio`（`local_z <= scene_z + tol` 深度前置率）+ `hand_overlap`（`region_masks[:, 2:6]` 手部掩码重叠率，直接标明手在脸前！）+ `mask_soft` | `4` | **直接根治 `pair_349 / pair_228 / pair_342` 手遮脸融化重影与 `pair_1290` 帽檐阴影发黑！** |

- **汇总输入维度**：`10 + 17 + 8 + 4 = 39` 维静态几何特征 → 经 2 层 `LayerNorm + Linear(39, d_model) + SiLU + Linear(d_model, d_model)` + 局部 2D 深度可分离卷积（`3×3 DWConv`，在目标 face grid 上做轻量邻域感知，零 Qwen Hidden 依赖！）生成最终静态 `Q_face`。
- **硬件遮挡保护**：当某 token 的 `hand_overlap > 0.5` 或 `unoccluded_ratio < 0.2` 时，几何软掩码 $M_{\text{face}}$ 自动额外乘以可见衰减因子 $w_{\text{vis}} = \text{clamp}(\text{visibility} \cdot \text{unoccluded}, 0, 1)$，物理上杜绝向被手遮挡的 token 写入人脸残差！

---

## 4. 解耦双路注入与层级/时段分工（Section 2.3 & 2.4）

基于 P0 任务 0.2（等预算时间窗）与任务 0.3（层级消融）的铁证，V3 采用**中/深层解耦双路注入**：

$$R^{\text{ID}} = \text{CrossAttn}_{\text{ID}}(Q_{\text{face}}, K_{\text{id}}, V_{\text{id}}), \qquad R^{\text{det}} = \text{CrossAttn}_{\text{det}}(Q_{\text{face}}, K_{\text{det}}, V_{\text{det}})$$

$$\Delta H_l(\sigma) = M_{\text{face}}^{\text{vis}} \odot \Big(\; \alpha_l \cdot g^{\text{ID}}_l(\sigma) \cdot P_l^{\text{ID}}(R^{\text{ID}}) \;+\; \beta_l \cdot g^{\text{det}}_l(\sigma) \cdot P_l^{\text{det}}(R^{\text{det}}) \;\Big)$$

### 4.1 层级与时段默认配置（直接由 P0 实测锚定）

| 支路 | 注入层（剔除破坏背景的浅层 `[3, 7]`！） | 时间步门控 $g_l(\sigma)$（40 步 ODE） | 输出投影头 $P_l$ | 职责 |
|---|---|---|---|---|
| **ID 支路 (`R_ID`)** | **中层 4 层：`[11, 15, 19, 23]`**（备选扩展 6 层 `[11, 13, 15, 17, 19, 23]`） | 平滑梯形窗：高噪 `σ > 0.82` 为 `0`；`[0.72, 0.82]` 线性爬坡；**中噪 `[0.30, 0.72]` 为 `1.0`**；低噪 `[0.15, 0.30]` 平滑回落至 `0.2` | 独立零初始化 `LowRankResidualHead(4096, rank=64)`（`up.weight = 0`） | 在五官结构成型窗口塑造本人的骨相、眼形、鼻唇比例，且零背景泄漏（P0 实测 `bg_l1 = 0.0340`） |
| **Detail 支路 (`R_Detail`)** | **中深/深层 4 层：`[19, 23, 27, 31]`**（在 `19, 23` 与 ID 协同，在 `27, 31` 独占精修） | 平滑梯形窗：`σ > 0.68` 为 `0`；`[0.55, 0.68]` 线性爬坡；**中低噪 `[0.05, 0.55]` 为 `1.0`** | 独立零初始化 `LowRankResidualHead(4096, rank=48)`（`up.weight = 0`） | 承接 DINOv2/MetaCLIP 视觉特征与感知监督，在非脸泄漏最低的深层/后半程恢复清晰眼神、眼镜框、牙齿、妆容与肤质 |

### 4.2 原生能力保护契约（8 项硬指标全部满足）

1. **两路完全独立可调**：推理 API 暴露 `id_strength`（全局缩放 $\alpha_l$）与 `detail_strength`（全局缩放 $\beta_l$），以及逐层列表 `id_gains` / `detail_gains`。
2. **双路严格零初始化**：$P_l^{\text{ID}}.\text{up} = 0$、$P_l^{\text{det}}.\text{up} = 0$，保证训练第 0 步与原生基线像素差严格为 0。
3. **支持独立关闭**：任一支路设为 `0` 即完全跳过该路计算与加法；两路均为 `0` 时 `StaticWriterV3` 绑入 `None` 上下文，**40 步速度场与输出像素与原生 Qwen 比特级严格一致**。
4. **层与时间步显式调度**：$g^{\text{ID}}_l(\sigma)$ 与 $g^{\text{det}}_l(\sigma)$ 先采用由 P0 锁定的确定性分段线性/余弦包络（训练期与推理期一致，消除训练-推理时段失配！），待 Stage 2 后再评估是否开放受限可学习标量微调。
5. **零动态 Hidden 依赖**：$R^{\text{ID}}$、$R^{\text{det}}$ 及 $P_l^{\text{ID}}(R^{\text{ID}})$、$P_l^{\text{det}}(R^{\text{det}})$ 在 40 步去噪开始前**一次性预计算完成**，每步仅按标量 $g_l(\sigma)$ 缩放相加，推理额外延迟 `< 1.5%`！
6. **相对残差幅值监控与软限幅选项**：记录每层 `delta_rms / attn_rms`（纯只读观测或训练期幅度正则 $\mathcal{L}_{\text{reg}}$，绝不把动态 `attn_rms` 作为推理期条件输入！），防止重演 V2 L07 冲到 `113.3%` 的灾难。
7. **新旧代码与权重彻底隔离**：V2 留在 `src/pose_control/faceid_v2/` 与 `qwen21_single_static_faceid_v2_1`；V3 新建 `src/pose_control/faceid_v3/` 与 `qwen21_single_static_faceid_v3_1`，互不污染。

---

## 5. 预计参数量与显存测算（`d_model = 512`, `base = 4096`）

| 子模块 | 配置规格 | 精确参数量预估 |
|---|---|---:|
| Bias-Free ArcFace ID Projector | `512 → 1024 → 16×512` (无 bias) + RMSNorm | `8.91M` |
| DINOv2-Giant Multi-Scale Projector (3 层 `1536 → 512`) | 3×`Linear(1536,512)` + 融合投影 + 2D PE | `2.62M` |
| ID Resampler (2 层 `dim=512, heads=8, ff_mult=4`) | 复用 `PerceiverAttention` + `FeedForward` | `6.30M` |
| Detail Cross-Attn Bank (2 层 `dim=512, heads=8, 32 queries`) | ArcFace+Part Queries 检索 DINOv2+2D PE | `6.32M` |
| Static Geo Query Encoder `F_geo` | `39 → 512 → 512` + 3×3 DWConv + Norm | `0.29M` |
| 双路 Spatial `PerceiverAttentionCA` (`ID` + `Detail`) | 2 × `PerceiverAttentionCA(dim=512, kv_dim=512)` | `2.10M` |
| 公共升维投影 (`512 → 4096` × 2 路) | 2 × (`LayerNorm(512)` + `Linear(512, 4096, bias=False)`) | `4.19M` |
| 4 层 ID 零初始化头 (`rank=64`) | `4 × (4096×64 + 64×4096)` | `2.10M` |
| 4 层 Detail 零初始化头 (`rank=48`) | `4 × (4096×48 + 48×4096)` | `1.57M` |
| **V3 合计可训练参数** | （对比 V2 `29.66M`） | **约 `34.40M`** |

> 若将 ID 扩至 6 层 `[11,13,15,17,19,23]` 或将 `d_model` 升至 `640`，参数量仍控制在 `36M – 48M` 区间，远低于过拟合风险线，单卡 RTX 6000D（85 GiB）训练余量极充裕。
