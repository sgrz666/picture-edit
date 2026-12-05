# 2.qwen-test/ —— Qwen 基座综合测试组（技术线 2 与原型）

本组集中 Qwen-Image-2.1（7B 单流 DiT）迁移线上"综合测试与早期原型"性质的实验：最早的双人交互探索、官方 Union 控制网直接迁移验证，以及跨架构的十六条件极限基准。它与 `3.singel man/`（单人）、`4.two man /`（双人）分工——本组偏"跑通/对照/原型"，后两者偏"训练/能力落地"。

## 里面有什么

- `qwen-2.1-test/` —— Qwen-Image-2.1 最早的双人/交互编辑探索原型：构建候选人物库、交互测试集与 dual adapter 冒烟。`data/testset/pairs/` 下 `hard_01~05` + `medium_01/02` 共 **7 组**源-目标对（每组含 A_source/B_target 与 README），这是 **workflow 测试集 7 对的来源**；`experiment/results/` 含 overfit_inter01（500 步 +17.50 dB）等。
- `16-test/` —— 十六条件高难度多条件编辑综合基准：6 大 stage 跨 DeepGen / Qwen21 / BFS / PEI2I 对比，确立"两阶段解耦管线（Qwen21 Body Adapter 定姿态构图 → BFS/Face Retargeting 局部精修）"为最佳落地路线。
- `qwen21_union_migration_v1/` —— 官方 `Qwen-Image-2.1-Fun-Controlnet-Union` 直接迁移与小样本验证：固定 commit/revision 加载 Union 权重，仅补一层"参考图输入"适配，过三关（官方复现 / 接入契约 / 效果比较）验证不训练能否直接用于本项目。含完整脚本、`report/METRICS.md` 与续跑机制。

## 与上下层的关系

- 上游：Qwen-Image-2.1 基座（`/data/shangguanrz/pic-edit-models/Qwen-Image-2.1`）、`research/qwen21_controlnet_transfer_20261015/`（Union 架构审计，被 `qwen21_union_migration_v1` 执行验证）。
- `qwen-2.1-test/data/testset/pairs/` 供给 `workflow/` 测试集；**`workflow/batch.sh` 与 `workflow/report.py` 依赖此路径**，改动或移动该目录会破坏 workflow 测试复验。
- 下游：`qwen21_iper_body`（单人主实验）、`qwen21_hi4d_dual`（双人）在能力上继承并超越本组的原型结论；`16-test/` 的跨架构结论为全项目路线定调。

## 注意与坑

- 改 `qwen-2.1-test/data/testset/pairs/` 前务必同步检查 `workflow/batch.sh`、`workflow/report.py`，它们硬编码引用此路径。
- `qwen21_union_migration_v1` 是"执行验证"而非训练实验：它只给出 Union 权重能否直接用的证据，若第 3 关显示需要训练才另立实验，不替换现有 Dual Adapter 或双人工作流。
- 本组不收单人/双人正式训练权重（那些在分组 3、4）。
