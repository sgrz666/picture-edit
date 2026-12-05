# 1.deepgen experiment/ —— DeepGen 基座全部实验（技术线 1）

本组收纳技术线 1 的全部实验：在 DeepGen-1.0-diffusers（2.47B MMDiT，冻结）上挂载自研 Unified SMPL-X Adapter V6/V6.4/V6.5，做单人多程训练、定量评测、消融与面部/细节门禁。它覆盖从适配器冒烟、20k 步长程训练，到受控 vs 无控制消融、显存悬崖复现、面部单层注入门禁 FAIL（直接推动转向 Qwen-Image-2.1）的完整证据链。

注意：本文件是 2026-10-13 重组后的重写版，替掉了此前误放在此处的"deepgen早期实验"占位说明（该占位目录已不存在，其内容早在 `cleanup_20261003` 归档或并入早期 run）。

## 里面有什么

- `champ/` —— CHAMP 域外动作上的手势重定向子分组（见 `champ/README.md`）。
- `iper/` —— iPER 数据集上的 V6 适配器单人长程训练与评测子分组，含 11 个顶层 run + 1 个软链 + 1 个错嵌 run（见 `iper/README.md`）。
- `tiktok_00001_condition_repair/` —— TikTok 00001 上 4 种 SMPL-X 条件通道修复方案对比，44 张分阶段对比图。
- `tiktok_objective_eval/` —— TikTok 00001 单步单样本时间步扫描（t=0~1000），建立客观保真基线，并印证面部 schedule 在去噪晚期退出的根因。
- `tiktok_overfit_sanity_full/` —— V6.5 面部适配器两阶段门禁完整裁决（verdict=FAIL），是终结"单模型内单层揉合面部"方案、转向 Qwen/BFS 的关键证据。
- `v6_condition_inspection/` —— V6 多模态条件（深度/法线/姿态/语义）投影一致性检查，训练前的管线排错前置检查。

## 与上下层的关系

- 上游：技术线 1 的基座 `DeepGen-1.0-diffusers` 与自研 `Unified SMPL-X Adapter`（代码在 `src/pose_control/deepgen_*`）。
- 本组产物是 DeepGen 侧的全部定量结论来源，被上层总报告与 `2.qwen-test/16-test/` 的跨架构对比引用。
- 下游承接：`3.singel man/`（Qwen 迁移线单人）、`4.two man /`（双人）在能力上超越本组，但本组的消融与门禁结论（尤其面部单层注入 FAIL）是迁移决策的直接动因。

## 注意与坑

- `iper/iper_adapter_v1/` 内错嵌了一个 `iper_v65_face_overfit_024_6`（1500 步面部过拟合 run），应在归位时移到 `iper/` 顶层；归位前其证据链仍可用，但会干扰 iper 子分组的计数。
- `iper/iper_v6_comparative_3000` 原为指向 `/data/shangguanrz/pic-edit-archive/` 的软链；该归档区已于 2026-11-18 整体删除，链接随之移除。
- `iper/iper_adapter_finetune_v1/condition_cache/`（584 个 SMPL-X 特征）是 V6 系列共享依赖，**不可删**；`iper_v6_native_20k_v1/checkpoint_best.pt` 是单人基准权重，同样不可删。
- `iper_v6_20k_eval_final` 评测用的是 dev-val 验证集（非 test），引用其 +7.07 dB 结论时勿混淆数据集。
