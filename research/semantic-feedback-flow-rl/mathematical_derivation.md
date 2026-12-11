# 数学推导与理论边界（Mathematical Derivation）

> 本文档整理 `qwen21_semantic_rl` 所使用的核心公式，并明确区分**标准全图 PPO/GRPO** 与**区域级代理目标**、**SDE 转移概率**与**确定性 ODE 轨迹**之间的数学边界。

---

## 1. Qwen-Image-2.1 Flow Matching 约定

与 `diffusers` `train_dreambooth_lora_qwenimage21_img2img.py` 及本仓库 `src/pose_control/qwen21_full/execution.py` 严格一致：

设干净目标潜变量为 $x_0 \in \mathbb{R}^{B \times T \times 64}$（其中 $T = t_h \cdot t_w$ 为 16× 下采样后经 `_pack_latents` 打包的图像 token 数，$C=64$），标准高斯噪声 $\epsilon \sim \mathcal{N}(0, I)$，噪声调度 $\sigma \in (0, 1]$：

$$x_\sigma = (1 - \sigma) x_0 + \sigma \epsilon, \qquad v_{\text{target}} = \epsilon - x_0.$$

模型以打包条件潜变量 $c_{\text{lat}}$ 与 VLM/文本嵌入 $c_{\text{txt}}$ 为条件，仅截取目标 token 尾段输出预测速度场 $v_\theta(x_\sigma, \sigma, c) = \text{Transformer}_\theta([c_{\text{lat}}, x_\sigma], \sigma, c_{\text{txt}})_{[:, -T:]}$。对应干净图一步预测（Tweedie 形式）为：

$$\hat{x}_0 = x_\sigma - \sigma v_\theta(x_\sigma, \sigma, c).$$

---

## 2. Token 级 Flow-SDE 转移与对数概率

在降噪步 $\sigma \to \sigma_{\text{next}}$（$\Delta t = \sigma_{\text{next}} - \sigma < 0$）上，当该步启用 Flow-SDE（$\eta = \text{noise\_level} > 0$，$0 < \sigma < 1$）时，依据 Flow-Factory v0.5.0 与本仓库 `native_rl/objective.py::transition()`：

$$\sigma_{\text{diff}}^2 = \frac{\sigma}{1 - \sigma}\eta^2, \qquad \text{var} = \sigma_{\text{diff}}^2 (-\Delta t) > 0,$$

$$\mu_\theta(x_\sigma, \sigma) = x_\sigma \left(1 + \frac{\sigma_{\text{diff}}^2}{2\sigma}\Delta t\right) + v_\theta(x_\sigma, \sigma, c)\left(1 + \frac{\sigma_{\text{diff}}^2 (1 - \sigma)}{2\sigma}\right)\Delta t.$$

采样转移为 $x_{\sigma_{\text{next}}} \sim \mathcal{N}(\mu_\theta, \text{var} \cdot I)$。记实测保存的 BF16 动作张量（stop-grad）为 $a = \text{sg}(x_{\sigma_{\text{next}}})$，则单个通道 $d \in \{1,\dots,64\}$、第 $t \in \{1,\dots,T\}$ 个目标 token 的高斯对数密度为：

$$\ell_\theta(b, t, d) = -\frac{(a_{b,t,d} - \mu_{\theta,b,t,d})^2}{2\cdot \text{var}} - \frac{1}{2}\log(2\pi \cdot \text{var}).$$

- **现有实现（全图提前聚合）**：`native_rl/objective.py::transition()` 计算 $\frac{1}{64 T}\sum_{t,d} \ell_\theta(b,t,d)$，丢失了所有空间信息。
- **新接口 `flow_sde.transition_tokens()`**：仅对通道维求均值，保留空间目标 token 维度：

$$\ell_\theta(b, t) = \frac{1}{64}\sum_{d=1}^{64} \ell_\theta(b, t, d) \in \mathbb{R}^{B \times T}.$$

显然 $\frac{1}{T}\sum_{t=1}^T \ell_\theta(b, t) \equiv \text{objective.transition}()$ 返回的标量对数密度。

> **约束（禁止对 ODE 步套用概率比）**：确定性 Euler ODE 步满足 $\eta = 0$，转移分布退化为狄拉克 $\delta$ 测度，不存在连续高斯密度或有限 KL。因此只有显式开启 Flow-SDE 的步才允许记录 `Replay` 并参与 PPO ratio 计算。

---

## 3. 空间映射与重叠归一化

设目标画布高宽为 $(H, W) = (16\,t_h, 16\,t_w)$。通过目标骨架先验、候选 SDPose 关键点与交叉验证通过的 Judge bbox，我们在像素平面构建各语义区域 $r \in \mathcal{R}$ 的软掩码 $M_r^{\text{px}} \in [0, 1]^{H \times W}$：

1. **16×16 潜变量网格下采样**：$M_r^{\text{grid}} = \text{AvgPool2d}_{16\times 16}(M_r^{\text{px}}) \in [0, 1]^{t_h \times t_w}$。
2. **行优先展平**：与 `QwenImage21._pack_latents` 的 token 顺序一致（已设单元测试核验 token $t = \text{row}\cdot t_w + \text{col}$），得原始权重 $m_r^{\text{raw}} \in [0, 1]^T$。
3. **重叠归一化**（防止手部与交互区重叠部分被双重计分）：

$$m_r(t) = \frac{m_r^{\text{raw}}(t)}{\max\!\left(1,\; \sum_{r' \in \mathcal{R}_{\text{fg}}} m_{r'}^{\text{raw}}(t)\right)}, \qquad m_{\text{bg}}(t) = \text{clip}\!\left(1 - \sum_{r' \in \mathcal{R}_{\text{fg}}} m_{r'}(t),\; 0,\; 1\right).$$

**边界保护**：`hidden_states` 中的 `[source, pose, (Y0)]` 参考 token 与文本 token 均不参与 $t \in \{1,\dots,T\}$ 索引，所有空间监督与梯度掩码严格作用于目标序列尾部 `[:, -T:]`。

---

## 4. 区域级优势与 Region-aware Flow-GRPO 代理目标

### 4.1 组内区域优势（不跨区域叠加 GDPO）
对同一 Rollout Group 内 $G$ 张候选图 $i \in \{1,\dots,G\}$ 与每个语义区域 $r$，仅统计满足 `evaluable == True` 且 `confidence >= c_min` 的有效集合 $\mathcal{V}_r$：
- 若 $|\mathcal{V}_r| < n_{\min}$（默认 4）或组内标准差 $\sigma_r \le \sigma_{\text{floor}}$（默认 0.05，以 `[0,1]` 归一分计算），**跳过该区域**并置 $A_{i,r} = 0$（防止近零方差放大评分噪声）。
- 否则计算标准化并截断：

$$A_{i,r} = \text{clip}\!\left(\frac{R_{i,r} - \mu_r}{\sigma_r + \epsilon},\; -5,\; 5\right), \qquad \forall i \notin \mathcal{V}_r:\; m_{i,r} \leftarrow 0.$$

### 4.2 区域级策略优化代理目标（两种可选实现）

1. **默认区域代理目标（Task-Specified Region-wise PPO Proxy）**：
   对每个有效区域 $r$ 计算掩码加权平均对数概率比：

   $$\bar{\delta}_{i,r} = \frac{\sum_{t=1}^T m_{i,r}(t)\,(\ell_\theta(i, t) - \ell_{\theta_{\text{old}}}(i, t))}{\sum_{t=1}^T m_{i,r}(t) + \varepsilon}, \qquad \rho_{i,r} = \exp\big(\text{clamp}(\bar{\delta}_{i,r}, -20, 20)\big),$$

   $$\mathcal{L}_{i,r}^{\text{PPO}} = -\min\!\Big(\rho_{i,r} A_{i,r},\; \text{clip}(\rho_{i,r}, 1-\epsilon_{\text{clip}}, 1+\epsilon_{\text{clip}})\, A_{i,r}\Big).$$

2. **SpatialFlow-GRPO 对照模式（`region_objective: spatialflow_paper`, arXiv:2606.26872 Eq. 6–12）**：
   混合优势 $\hat{A}_{i,r}^{\text{mix}} = (1-\alpha(s)) A_i^g + \alpha(s) A_{i,r}$，采用面积幂次平衡权重 $\tilde{w}_{i,r} = \frac{(|M_{i,r}| + \tau)^\beta}{\sum_{r'}(|M_{i,r'}|+\tau)^\beta}$（默认 $\beta=0.7, \tau=10^{-2}$），在多区域重叠 token 上平均局部损失后再按 $\tilde{w}_{i,r}$ 聚合。

### 4.3 与全图联合概率标准 PPO 的本质区别（严正声明）

区域级掩码平均目标 $\mathcal{L}_{i,r}^{\text{PPO}}$ **是一个局部优化代理目标（Local Surrogate Objective），数学上不等价于全图联合分布的标准 PPO**：
1. **对数和 vs. 掩码均值**：若通道与 token 之间近似条件独立，全图联合对数似然比为 $\Delta_{\text{joint}} = \sum_{t=1}^T \sum_{d=1}^{64} \delta_{t,d}$；而在区域内除以 $\sum_t m_r(t)$ 相当于在**几何平均（per-token）尺度**上定义比率 $\rho_{i,r}$，避免了区域面积变化导致的 $\exp(\cdot)$ 尺度爆炸。
2. **非线性裁剪与注意力耦合**：由于 $\exp(\cdot)$ 与 $\text{clip}(\cdot)$ 的非线性性，$\sum_r w_r \mathcal{L}(\exp(\bar{\delta}_r), A_r) \neq \mathcal{L}(\exp(\sum_t \delta_t), A_{\text{global}})$；且 DiT 的自注意力在当前潜变量 $x_\sigma$ 上存在全局跨 token 耦合，区域掩码通过 $x_{\sigma_{\text{next}}}$ 梯度反传仅近似分配局部信用，而非真正因子化的独立子策略。

---

## 5. 全局约束与参考 KL

$$\mathcal{L}_{\text{global}} = -\frac{1}{G}\sum_{i=1}^G \min\!\Big(\rho_{i,\text{glob}} A_i^{\text{gdpo}},\; \text{clip}(\rho_{i,\text{glob}}, 1-\epsilon_{\text{clip}}, 1+\epsilon_{\text{clip}}) A_i^{\text{gdpo}}\Big),$$

$$\mathcal{L}_{\text{KL}} = \frac{1}{64\,G\,T}\sum_{i,t,d}\frac{(\mu_{\theta,i,t,d} - \mu_{\text{ref},i,t,d})^2}{2\cdot \text{var}}, \qquad \rho_{i,\text{glob}} = \exp\!\left(\frac{1}{T}\sum_{t=1}^T (\ell_\theta - \ell_{\theta_{\text{old}}})\right).$$

总 RL 目标：$\mathcal{L}_{\text{spatial\_rl}} = \lambda_{\text{region}} \mathcal{L}_{\text{region}} + \lambda_{\text{global}} \mathcal{L}_{\text{global}} + \beta_{\text{KL}} \mathcal{L}_{\text{KL}}$。

---

## 6. Correction SFT 与 Semantic Velocity Distillation

1. **Correction SFT（模式 A/B）**：在通过质量门的修正图 $Y_1$ 加噪状态 $x_\sigma = (1-\sigma)Y_1 + \sigma\epsilon$ 上，计算区域独立均值平衡的 Flow Matching 速度场损失（防止小面积手/脸被背景淹没）：

   $$\mathcal{L}_{\text{SFT}} = \lambda_g \cdot \text{mean}_{\text{all}}\|v_\theta - v_{\text{tgt}}\|^2 + \sum_{r} \lambda_r \cdot \frac{\sum_t m_r(t)\|v_{\theta,t} - v_{\text{tgt},t}\|^2}{\sum_t m_r(t) + \varepsilon}.$$

2. **Semantic Velocity Distillation（PE-OPSD 拓展）**：设同一加噪状态 $x_\sigma$ 与时间步 $\sigma$（offline 取自 $Y_1$ 加噪；on-policy 取自 Student 当前策略无梯度采样轨迹）：
   - Student 条件 $c_S = (\text{source}, \text{pose}, p_{\text{orig}})$；
   - Teacher 条件 $c_T = (\text{source}, \text{pose}, Y_0, p_{\text{orig}} + p_{\text{corr}})$（FrozenReference / EMA，强制 `stop-grad`）。
   - 错误区域加权速度场蒸馏损失（$w(t) = 1 + \alpha \cdot m_{\text{err}}(t)$）：

   $$\mathcal{L}_{\text{distill}} = \frac{\sum_{t=1}^T w(t)\,\|v_{\theta}(x_\sigma, \sigma, c_S) - \text{sg}[v_{\bar{\theta}}(x_\sigma, \sigma, c_T)]\|_2^2}{64\sum_{t=1}^T w(t) + \varepsilon}.$$

3. **多条件策略隔离禁令**：$c_S$ 与 $c_T$ 属于不同条件分布，$\pi_\theta(\cdot\mid c_T)$ 绝不得用于重算由 $c_S$ 采样的 PPO 策略比率 $\rho$。

4. **联合训练目标**：$\mathcal{L}_{\text{total}} = \lambda_{\text{rl}}\mathcal{L}_{\text{spatial\_rl}} + \lambda_{\text{distill}}\mathcal{L}_{\text{distill}} + \lambda_{\text{sft}}\mathcal{L}_{\text{SFT}} + \beta\mathcal{L}_{\text{KL}}$，默认采用分阶段交替调度并监控各损失梯度范数与两两余弦夹角。
