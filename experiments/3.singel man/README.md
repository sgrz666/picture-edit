# 3.singel man/ —— 单人姿态控制组（Qwen 迁移线）

本组收纳 Qwen-Image-2.1 迁移线上的**单人**姿态控制实验：在 iPER / TikTok 上训练身体（及面部分支）适配器、做四臂定量评测，以及围绕"提示词"的新实验（TikTok 逐样本 PE 重写）。它包含项目里程碑 `qwen21_iper_body`，也包含 DeepGen 侧面部过拟合在 TikTok 上的延续样本。目录名带空格（服务器遗留命名，shell 操作需引号包裹）。

## 里面有什么

- `qwen21_iper_body/` —— **项目里程碑**：Qwen-Image-2.1 身体控制主实验。iPER 上训练身体适配器，四臂评测 qwen21_on PSNR 25.86 dB、PCK@0.02 98.00%，全面超越 DeepGen；`full_20k/checkpoint_best.pt`（约 772 MB）是最强身体控制权重，被 `qwen21_hi4d_dual` 继承。核心矛盾：开 Body Adapter 后 Face ID 余弦由 0.819 降至 0.351，是当前主攻方向。
- `qwen21_tiktok_v3_smoke/` —— Qwen21 在 TikTok v3 的 Body/Face 双适配器冒烟，并预缓存离线条件/特征（24 个缓存为后续评测资产）。
- `tiktok_pe_prompt_rewrite_20261014/` —— **新的 PE 提示词重写实验**：把 workflow 的 PE 阶段搬到 TikTok 全量 10,850 对上，用 A+B+骨架三图喂 Qwen-Image-2.1-PE-I2I 生成逐样本动作提示词，替换训练中写死的固定提示词。全量在跑（K=2 多 worker），产物为 `prompts/<split>.jsonl` 提示词银行；训练侧接入尚差 3 个调用点（详见其 README §6）。
- `tiktok_v65_face_overfit_00001/` —— V6.5 面部适配器在 TikTok 00001（源 0014/目标 0074）的过拟合训练，确认固定条件下面部可记忆、但自由生成阶段不能保身份（与门禁 FAIL 吻合）。
- `tiktok_v65_pure_inference/` —— 不做训练，仅用已训 V6.5 面部适配器做 ON/OFF 纯推理对照，定性显示开面部适配器后背景/服装在去噪晚期出现全局流退化。
- `tiktok_v65_test_2steps/` —— V6.5 面部适配器 2 步级短步推理探针，前向链路正常但面部注入未在全轨迹收敛。

## 与上下层的关系

- 上游：Qwen-Image-2.1 基座、`workflow/pe_worker.py` 与 `workflow/pose_transfer/prompts.py`（PE 重写机制来源）、TikTok v3 数据集与 DWPose 骨架图。
- `qwen21_iper_body/full_20k/checkpoint_best.pt` 是单人能力顶点，直接作为分组 4 `qwen21_hi4d_dual` 的训练初始化（warm start）。
- 下游：`tiktok_pe_prompt_rewrite_20261014` 的提示词银行计划喂给 TikTok 训练入口（`train_iper_qwen21_body.py` 等），目前尚未接通。
- 与分组 1 `tiktok_*` 系列形成 DeepGen↔Qwen 在同一 TikTok 样本上的对照。

## 注意与坑

- `qwen21_iper_body` 的训练入口（`train_iper_qwen21_body.py` 等）当前**不传逐样本提示词**，所以 `tiktok_pe_prompt_rewrite_20261014` 的银行还接不进训练，需改 3 个调用点（属待批改动）。
- `tiktok_pe_prompt_rewrite_20261014` 不在 Git 版本控制（根 `.gitignore` 排除 `/experiments/*`），是真实丢失风险；提示词 embed 缓存 19.4 倍膨胀，必须落在 `/data`（`/` 盘仅剩约 92 GB）。
- 目录名 `3.singel man` 故意保留原拼写与空格（"singel" 为遗留错拼），shell 用引号或 `3.singel*man` glob。
