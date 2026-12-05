# 16-test/ —— 16 类高难度多条件编辑综合基准（DeepGen vs Qwen21 vs BFS vs PEI2I）

实验目的
- 设置极高挑战场景（长复合提示词、极端姿态形变、手托篮球道具、防背景泄漏），跨架构、跨条件测试模型综合能力，定位当前多任务极限与最佳落地路线。

里面有什么
- 提示词与脚本：`prompts.json`（zh/en 简/繁四版，典型为「雨夜西装男士托篮球」长提示词）、`prompts_16test.md`、`mk_prompts.py`、`derive_camera.py`、`render_ab_geometry.py`，以及 6 个 stage 运行脚本 `run_baseline_16test.py`、`run_deepgen_adapter.py`、`run_qwen_adapter.py`、`run_detailed_prompt.py`、`run_bfs_body.py`、`run_bfs_bracket_norm.py`、`run_pei2i.py`。
- `stage1_baselines/`：Qwen 基座直出（纯 Prompt）。
- `stage2_adapters/`（含 `stage2_cache/16test_pA_pA.pt`、`conditions_ab/`）：挂载 deepgen_adapter vs qwen_adapter。
- `stage3_detailed_prompt/`、`stage4_bfs_body/`（BFS Body LoRA `bfs_body_swap_v1.0_qwen_2.1.safetensors`）、`stage5_bfs_bracket_norm/`、`stage6_pei2i/`。
- `_smoke/`、`_smoke_bfs/`、`_smoke_dgad/`、`_smoke_qwad/`：各分支冒烟；`source/`：源图。
- 各 stage 目录下分布 96 张高清对照图与 `results.json`。

关键结论
- 全流程 6 大 stage 跨架构对比证实：1）纯 Prompt（Stage1）无法按图二精确摆姿，易遗忘篮球或复制图二背景；2）Adapter（Stage2）能强制肢体贴合，但「托篮球」局部交互若无细粒度手部条件易融合畸变；3）BFS LoRA 背景保持较好但仍依赖 Prompt 引导。
- 全项目启示：单阶段端到端网络无法同时兼顾「大幅度骨骼重定向 + 细粒度道具交互 + 面部 100% 冻结」，**两阶段解耦管线（Stage1 Qwen21BodyAdapter 确立姿态构图 → Stage2 BFS/Face Retargeting 局部高分辨率精修）是最佳落地路线**。

与其他实验的关系
- 综合评测与开源基准对比族（[../README.md](../README.md) 第 7.1 节），是 TikTok/DeepGen/Qwen 各线实验的顶层集成验证。见 [../../README.md](../../README.md)。
