# P3：Face-ID Adapter V3 训练策略与实验预算（待 P0/P1 监工审查后执行）

> **核心目标**：根治 V2 的三大训练病灶——① 500 步纯 FM 预热诱发的 99.9% 身份无关定位模板塌缩；② 识别器涨分但人眼 44:8 判输的“磨皮/糊齿/丢眼镜/重影”感知背离；③ 单点低噪（`σ=0.30`）与 40 步多步生成及原生保持之间的断层。
>
> **铁律**：分阶段逐项引入 Loss 并做小预算门禁验证，**严禁首次训练直接叠加全部 6 项 Loss**；所有阶段视觉 ROI 复核一票优先，不以单一自动指标替代视觉检查。

---

## 1. 候选总损失与分阶段引入路线图

$$\mathcal{L} = \mathcal{L}_{\text{FM}} + \lambda_f \mathcal{L}_{\text{FaceFM}} + \lambda_{\text{id}} \mathcal{L}_{\text{ID}} + \lambda_{\text{contrast}} \mathcal{L}_{\text{Contrast}} + \lambda_{\text{pres}} \mathcal{L}_{\text{Preserve}} + \lambda_{\text{detail}} \mathcal{L}_{\text{Detail}}$$

| 训练阶段 | 激活支路 | 激活的 Loss 组合 | 步数与目的 | 必须通过的阶段门禁（未过即停） |
|---|---|---|---|---|
| **Stage 0：代理校准与离线缓存** | 无正式训练 | 离线评估 3 种 ID 监督代理与真实 40 步 ODE 的秩相关 | ① 预提取 5,631 对 DINOv2-Giant & MetaCLIP 缓存；② 锁定最优 ID 监督位置（多低噪点 vs 2 步可微 rollout） | 确认代理相关性显著高于单点 `σ=0.30`，缓存 SHA256 全量审计通过 |
| **Stage 1：抗塌缩 ID 结构验证（核心第一枪）** | 仅 `R_ID`（中层 `[11,15,19,23]`），`R_Detail` 关闭 | $\mathcal{L}_{\text{FM}} + 0.25\mathcal{L}_{\text{FaceFM}} + \lambda_{\text{id}}\mathcal{L}_{\text{ID}} + \lambda_{\text{contrast}}\mathcal{L}_{\text{Contrast}} + \lambda_{\text{pres}}\mathcal{L}_{\text{Preserve}}$<br>（**取消纯 FM 预热！第 1 步起即同步启用 ID + Contrast + Preserve**） | **1,500 updates**（`val_16` 在 500 / 1000 / 1500 步评测 + **强制复跑 P0 任务 0.1 替换探针！**） | ① 离线 16 人跨身份残差余弦 **`< 0.60`**（彻底打破 V2 的 `0.98~0.999`！）；② 他人替换探针 `01E` 必须**肉眼可见向 Donor 偏移**且 `Δw600k_donor >= +0.05`；③ `bg_l1 <= 0.036`（零背景破坏）；④ `val_16` 视觉不劣于原生 |
| **Stage 2：视觉细节与局部感知验证** | 开启 `R_ID + R_Detail`（先冻结或低 lr 微调 `R_ID`） | 在 Stage 1 基础上仅新增 $\lambda_{\text{detail}}\mathcal{L}_{\text{Detail}}$（按 Target GT 姿态对齐的 DINOv2 + LPIPS + 五官区域加权） | **1,500 updates**（对照：无 Detail vs 有 Detail） | ① `laplacian_var >= 原生 116.7`（消除磨皮蜡质感）；② 视觉盲评中眼神/牙齿/手遮边界清晰度稳定持平或优于原生；③ 两路可独立开关且关闭 `R_Detail` 退回 Stage 1 |
| **Stage 3：编码器对照（DINOv2 vs MetaCLIP）与 4k 正式 SFT** | 完整 V3 双路 | 沿用 Stage 1+2 过审配方 | 先用 1,500 步等预算对照 `DINOv2-Giant` vs `MetaCLIP ViT-L/14`，胜出者扩训至 **4,000 updates** | `val_40` 全部 40 对盲测视觉胜出原生 Qwen，且 `w600k / Glint / NME / Body17 / Hands42 / bg_l1 / 清晰度` 全面达标后，方由监工决定是否解封 `test_64` 终审 |

---

## 2. 三项重点监督机制的深度设计

### 2.1 重点一：身份监督位置（弥合单步 `σ=0.30` 与 40 步 ODE 的断层）

V2 仅在单个固定低噪点 `σ=0.30`、每 4 个 microbatch 的 1 个上计算单步线性反推 $\hat{x}_0 = x_t - \sigma v_\theta(x_t, \sigma)$，存在两大缺陷：① 仅覆盖单点时间步，未对齐中噪成型区；② 单步外推图比真实 40 步解码图平滑，导致优化方向偏向“平滑模板”。

**Stage 0 先跑 0.5 天低成本代理相关性验证**（基于 V2 与原生 Qwen 在 `val_16` 上比较以下 4 种代理打分与真实 40 步 ODE `w600k / Glint` 的 Spearman 相关系数）：

| 候选监督位置 | 机制 | 单步显存 / 耗时估算（RTX 6000D 85GB） | 利弊与推荐优先级 |
|---|---|---|---|
| **A. 多低噪区间连续采样（WithAnyone 改良版）** | 从 `σ ∈ [0.15, 0.55]`（覆盖 V3 `g_ID(σ)` 主窗口！）每 update 在 **2/4 microbatch** 计算 1-step $\hat{x}_0$ → VAE decode → `align_face_rgb` → 冻结 ArcFace | ~30 GiB / ~1.2× V2 耗时 | 显存极低、覆盖连续中低噪区间、修复了 V2 仅 25% 样本见 ID 梯度的短板；**作为 Stage 1 首选默认基线** |
| **B. 2 步可微截断 Euler Rollout（Micro-Rollout）** | 从中噪 `σ_1 ∈ [0.50, 0.65]` 走 1 步可微 Euler 到 `σ_2 = 0.25`，再走 1 步预测 $\hat{x}_0$（结合 `gradient_checkpointing`），每 2 update 触发 1 次 | ~48–56 GiB / ~2.1× V2 耗时 | 梯度真实穿越两步 ODE 动力学（最贴近 PuLID 4 步 Lightning 思路，且无需另训蒸馏模型！）；**作为 Stage 1 必做等预算对照** |
| **C. 快速教师 / 4 步蒸馏辅助监督** | 需额外维护 Qwen-Image-2.1 4 步蒸馏教师或 Turbo LoRA | ~60+ GiB + 存在与 40 步原版基座的分布偏移风险 | 暂列低优先级备选（Qwen-Image-2.1 官方原版并非 4 步 Lightning 模型，硬套 Turbo LoRA 会引入教师域漂移） |

### 2.2 重点二：局部感知与五官细节监督 $\mathcal{L}_{\text{Detail}}$

**核心原则**：**仅在存在同身份真实 Target GT 时、严格按 Target GT 姿态与对齐网格监督**，**严禁**跨不同姿态将生成脸与 Source 源脸逐像素对齐！

1. **双尺度 Target-GT 对齐裁剪（直接复用并扩展仓内 `face_loss_alignment.py`）**：
   - 利用已验证的 `build_arcface_alignment_grid(target_landmarks5, canvas_hw, output_size=224)`（`face_loss_alignment.py:L58` 原生支持 `224`！），将预测解码脸 $\hat{I}_{\text{face}}$ 与真实目标图 $I^{\text{GT}}_{\text{face}}$ 在**完全相同的采样网格**下对齐至 `224×224`，彻底消除插值几何偏差。
   - **关键防遮挡屏蔽**：利用 `NativeLocalConditionV4` 的目标可见性掩码（对齐至同 `224×224` 网格），仅在**非手遮挡的有效目标人脸区域**计算细节损失，防止强迫模型抹除挡在脸前的手或帽檐！
2. **复合局部细节目标**：
   $$\mathcal{L}_{\text{Detail}} = w_{\text{dino}} \cdot \big(1 - \cos_{\text{patch}}(\Phi_{\text{DINO}}(\hat{I}_{\text{face}}), \Phi_{\text{DINO}}(I^{\text{GT}}_{\text{face}}))\big) + w_{\text{lpips}} \cdot \text{LPIPS}(\hat{I}_{\text{face}}, I^{\text{GT}}_{\text{face}}) + w_{\text{part}} \cdot \mathcal{L}_{\text{L1/Grad}}^{\text{eyes+mouth+nose}}$$
   - **DINOv2 patch 余弦损失**：监督局部语义纹理与高频结构对齐（使用轻量冻结 `dinov2-small/base` 或共享特征，不引入像素过拟合）；
   - **LPIPS 感知损失**：直接惩罚 V2 造成的蜡质磨皮、模糊与重影；
   - **五官局部梯度/高频加权**：基于 Target 72 点关键点在眼周、鼻翼、唇齿区域施加 2× 局部 Sobel 梯度 L1 权重，专门根治 `pair_469 / pair_1122` 牙齿粘连与眼线模糊。

### 2.3 重点三：身份对比监督 $\mathcal{L}_{\text{Contrast}}$（借鉴 WithAnyone 并修复全部源码缺陷）

P0 实测证明，仅用正样本余弦损失 `1 - cos(gen, src)` 在强 FM 背景下无法阻止 Adapter 退化为平均脸模板；必须显式加入**对比身份损失**强制推开不同身份的生成表征与残差方向！

1. **严格防“同人误作负例”的负样本池构建（适配本仓小红书 921 个 `note_id` 训练集）**：
   - **正样本**：当前对的生成脸特征 $\hat{e}_i$（梯度回传）与**跨姿态源脸**真实特征 $e^{\text{src}}_i$（`detach`，同人不同姿态/表情，天然抑制 copy-paste！）。
   - **安全负样本池（Cross-Note Hard-Filtered Bank, $K = 2,048$）**：
     - 从 921 个训练 `note_id` 预先提取每个 note 的原型 ArcFace 向量；
     - 采样负例时**双保险过滤**：① 严格排除当前 `note_id`；② **同时排除与当前源脸 GlintR100 余弦 `> 0.35` 的所有其他 note**（彻底杜绝同一博主跨 note 发帖被误作负例！）；
     - 结合批内其他不同 note 样本组成 `InfoNCE(temperature = 0.07 ~ 0.10)`：
       $$\mathcal{L}_{\text{Contrast}} = -\log \frac{\exp(\cos(\hat{e}_i, e^{\text{src}}_i) / \tau)}{\exp(\cos(\hat{e}_i, e^{\text{src}}_i) / \tau) + \sum_{j=1}^{K} \exp(\cos(\hat{e}_i, e^{\text{neg}}_j) / \tau)}$$
2. **显式修复 P1 审计发现的 WithAnyone 两处源码 Bug**：
   - 修复 `train.py:L443` `gt_images` 处于 `[-1, 1]` 未映射回 `[0, 255]` / 统一对齐尺度的数值 Bug（本仓 `decode_qwen64` 固定输出 `[0, 1]`，经 `* 2 - 1` 送入 TorchScript ArcFace，完全可控）；
   - 修复 `train.py:L489` 仅检查 `t[0] > 0.6` 导致批内其余样本误门控的 Bug，改为逐样本严格 `sigma_i <= sigma_max` 掩码！
3. **可选特征级反塌缩辅助诊断/轻量正则**：在线记录每 50 步 batch 内不同人物 `R_ID` 残差的平均两两余弦 `batch_residual_cross_id_cos`；若 Stage 1 早期仍高于 `0.75`，可对跨人 `ID Token Bank` 施加极轻量正交去相关正则。

### 2.4 原生能力保持损失 $\mathcal{L}_{\text{Preserve}}$（借鉴 PuLID `L_align`）

P0 证实浅层+早期步注入会经后续注意力扩散破坏非脸区。除架构上剔除浅层 `[3,7]` 与高噪早期门控外，在训练期加入**同噪声无 Adapter 旁路保持损失**：
- 对每个训练微批（或以 50% 概率），用**完全相同的 `(x_t, σ, cond)` 关闭 V3 Adapter** 执行一次 `torch.no_grad()` 前向，获得原生速度场 $v_{\text{native}}$（仅增 ~25% 前向开销，无显存保留）；
- 在**目标脸外可靠区域** $M_{\text{nonface}} = M_{\text{valid}} \odot (1 - M_{\text{face\_dilated}})$ 上最小化速度场漂移：
  $$\mathcal{L}_{\text{Preserve}} = \frac{\big\| M_{\text{nonface}} \odot (v_{\text{V3}} - v_{\text{native}}) \big\|_2^2}{\sum M_{\text{nonface}} + \epsilon}$$
- 物理意义：直接封死“脸内残差经后续注意力泄漏到衣服、背景、手部”的通路，确保 `bg_l1` 与 `Hands42` 严格不退化。

---

## 3. 梯度范数、方向冲突与实际生效次数监控规范

为彻底避免训练黑盒，V3 训练脚本在 `training.jsonl` 中强制每 50 updates 执行一次**分项梯度诊断**（类似 V2 的 `id_norm` 探针，但扩展到全部活跃 Loss）：

1. **逐项梯度 L2 范数**：`grad_norm_fm`, `grad_norm_face_fm`, `grad_norm_id`, `grad_norm_contrast`, `grad_norm_detail`, `grad_norm_preserve`（分别按 `ID 支路参数` 与 `Detail 支路参数` 分组统计）。
2. **逐对梯度方向余弦（冲突监控）**：
   - `cos(g_FM, g_ID)`、`cos(g_FaceFM, g_ID)`：若连续 200 步 `< -0.20`，说明 FM 与 ID 强烈对抗，触发告警或调降 `λ_f`；
   - `cos(g_ID, g_Detail)`：检查身份支路与细节支路在共享层 `[19, 23]` 是否冲突；
   - `cos(g_ID, g_Preserve)`：检查身份注入是否与非脸保持冲突。
3. **实际生效次数与残差健康度**：
   - 累计记录每项 Loss 实际非零反传次数 `active_steps_{id,contrast,detail,preserve}`；
   - 记录各层实测 `delta_rms / attn_rms` 比值及批内跨人残差余弦 `cross_id_cos`（要求 `< 0.60`）。

---

## 4. 实验预算与里程碑计划（单卡 RTX 6000D 85 GiB）

| 阶段 / 实验组 | 目的 | 步数 / 样本 | 预计单卡峰值显存 | 预计耗时（单卡 RTX 6000D） | 产物与放行条件 |
|---|---|---|---:|---:|---|
| **Stage 0.1**：视觉缓存预提取 | 5,631 对源脸提取 `DINOv2-Giant` + `MetaCLIP` 缓存 | 5,631 对 | ~12 GiB | **0.5 小时**（约 15 GB 落 `/data/shangguanrz/`） | 缓存 SHA 审计报告 |
| **Stage 0.2**：ID 监督代理校准 | 比较 1-step 多 `σ` vs 2-step rollout 与 40 步 ODE 相关性 | `val_16` | ~52 GiB | **0.5 小时** | 相关性表，锁定 ID 监督方式 |
| **Stage 1A**：V3 `R_ID` 核心验证（1-step 多 `σ`） | 验证双编码器 + 五官 Query + `ID+Contrast+Preserve` 破除塌缩 | 1,500 updates | ~32 GiB | **3.5 小时** | 跑 `val_16` + **0.1 替换探针**，过门禁才进 Stage 2 |
| **Stage 1B**：2-step 可微 Rollout 对照 | 等预算验证 2-step rollout 是否显著优于 1-step 多 `σ` | 1,500 updates | ~54 GiB | **6.0 小时** | 对比 1A vs 1B 视觉 ROI 与 `w600k/Glint`，二选一锁定 |
| **Stage 2**：`R_Detail` + `L_Detail` 细节恢复 | 消除磨皮蜡质感、恢复清晰五官/牙齿/手遮边界 | 1,500 updates | ~38 GiB | **4.0 小时** | `val_16` 盲评清晰度 + 身份双胜出 |
| **Stage 3A**：视觉编码器消融（`MetaCLIP` 对照 `DINOv2`） | 等预算二选一（1,500 步快速对决） | 1,500 updates | ~36 GiB | **3.5 小时** | 盲评 ROI + 自动指标选优 |
| **Stage 3B**：胜出方案正式 SFT + `val_40` 盲评 | 正式收敛训练与留出验证验收 | 4,000 updates | ~38–54 GiB | **9 – 14 小时** | `val_40` 全量指标 + 40 对盲评 HTML 交监工审定 |
| **合计预算（P2+P3 全探索至 `val_40` 验收）** | 含全部对照与中间验证 | ~10,000 updates 总计 | `<= 56 GiB`（85 GiB 安全余量 > 28 GiB） | **约 27 – 32 GPU·小时**（双卡并行约 **14–16 小时墙钟时间**） | 全部通过后再由监工批复是否解封 `test_64` 与后续 P4 扩训 |

> **统一视觉与自动验收标准（贯穿每一阶段）**：
> - 所有阶段均产出未增强 112×112 人脸 ROI 对照页（固定顺序 `Source | Target GT | 原生 Qwen | V2 | V3`）与随机打乱盲测页；
> - 逐图核查 10 项视觉维度（眼形眼神、鼻尖鼻翼、嘴角唇齿、脸形下颌、年龄感、眼镜痣妆容、表情自然度、转头俯仰、遮挡关系、磨皮模糊重影）；
> - 保留 `GlintR100`、`w600k`、五点 `NME`、清晰度（`Laplacian / Tenengrad`）、SDPose `Body17`、`Hands42`、背景保持 `bg_box_l1`、显存与耗时全套指标，不以单一自动分否决视觉结果。
