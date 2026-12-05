# iper/ —— iPER 数据集上的 V6 适配器单人长程训练与评测（技术线 1）

本子分组是 `1.deepgen experiment/` 的核心，集中了在 iPER 数据集上围绕自研 Unified SMPL-X Adapter（V6 / V6.4 / V6.5）的全部单人实验：从最早冒烟、原生 20k 步长程训练、共享条件缓存建立，到受控/无控制定量评测、显存悬崖复现、细节与面部分支过拟合门禁。11 个顶层 run + 1 个软链 + 1 个错嵌 run，每个目录内已有详细人工 README，下面只给一句话定位。

## 里面有什么（逐个 run）

- `iper_v6_native_20k_v1/` —— V6.3 原生 20k 步正式训练基准：4k 步收敛拐点、16k 步峰值 PSNR 28.20 dB；`checkpoint_best.pt` 在此（约 1.59 GB）。
- `iper_adapter_finetune_v1/` —— V6 共享条件库与 3k 微调：`condition_cache/`（584 个 iPER SMPL-X 特征，V6 系列共享依赖，**不可删**），50 样本 PSNR 22.61 dB。
- `iper_adapter_v1/` —— V6 适配器最早冒烟（100 步，约 1.03 GB），验证链路可跑通；**内含错嵌的 `iper_v65_face_overfit_024_6/`**。
- `iper_v6_native_finetune_v1/` —— V6 原生微调对照基线，仅保留 `checkpoint_best/last.pt`。
- `iper_v6_20k_eval_final/` —— V6.3 最终 50 样本权威评测：受控 vs 无控制 +7.07 dB PSNR（dev-val，非 test）。
- `iper_v6_20k_eval_step4000/` —— 加载 Step4000 检查点评测时复现显存悬崖（OOM 中断，未出定量结果），推动评估脚本加 `empty_cache()`。
- `iper_v6_testdata_eval/` —— testdata 50 样本评测，受控 +6.9 dB，泛化稳定。
- `iper_v64_detail_overfit_024_6/` —— V6.4 细节分支在 iPER 024_6 的 1500 步过拟合：改善面/手局部纹理，但手部 PCK 未达标，门禁未全过。
- `iper_v65_face_overfit_smoke/` —— V6.5 面部适配器 200 步冒烟，为长训练探路。
- `iper_v65_face_overfit_024_6/`（**错嵌于 `iper_adapter_v1/` 内，待归位**）—— V6.5 面部适配器在 iPER 024_6 的 1500 步过拟合，6 个阶段检查点；面部分支未提供正向信号，印证单层注射收益有限。
- `iper_v6_comparative_3000/`（原为指向 `/data/shangguanrz/pic-edit-archive/` 的软链）—— V6 三千步横向对照网格；归档区已于 2026-11-18 整体删除，内容不可再取得。
- `iper_test/` —— 512×512 分辨率适配器直出视觉样本（无结构化 JSON）。
- `iper_test_1024/` —— 1024×1024 高分辨率直出，对比"同分辨率直出 vs 低分辨率上采样"两条路径。

## 与上下层的关系

- 上游：`src/pose_control/deepgen_*`（V6 适配器）、iPER 数据集、`iper_adapter_finetune_v1/condition_cache/` 共享条件库。
- 本子分组是 DeepGen 侧单人能力的全部定量来源；`iper_v6_native_20k_v1` 的权重被上层总报告记为 V6 基准。
- 下游：`tiktok_overfit_sanity_full/`（同组散放 run）的面部门禁 FAIL 结论，与 `iper_v65_*` 系列共同终结了 DeepGen 面部单层方案，直接驱动向 Qwen-Image-2.1 迁移。

## 注意与坑

- `iper_v65_face_overfit_024_6` 错嵌在 `iper_adapter_v1/` 下，统计 iper 子分组 run 数时勿遗漏或重复计数；归位到本层顶层是待办。
- `iper_v6_native_20k_v1` 磁盘当前仅保留 `adapter_step_12000.pt` + best/last，评测引用的 `adapter_step_20000.pt` 已归档清理，复验时走归档路径。
- `iper_v6_20k_eval_final` 用 dev-val、非 test，引用 +7.07 dB 时注意数据集口径。
