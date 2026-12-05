# Hi4D v4 动作绑定复审（2026-10-30）

目的：独立区分 v4 提示词库的动作事实错误与现役训练条件未切库的问题。保留 v1/v2/v3/v4 库和训练产物，不重写提示词，不启动训练或 PE 调用。

`consumer_audit.json` 记录下游 selection、condition、冻结缓存与 checkpoint 的实际版本/SHA；`geometry_audit.json` 记录全库逐人几何重算与动作断言矛盾；`live/` 从当前 bank 重新渲染完整正文（包含 interaction）与预期四图顺序。`evidence/` 为旧版 QC 的只读副本，只作对照；部分图早于最后装配，不能视作当前正文的逐图验收。

结论和复现命令见 [FINDINGS.md](FINDINGS.md)：v4 人物槽位/缓存对应无错，但二维投影被写成 3D 动作事实，且被检查的旧训练链仍是 v1。审计建议为 `NEEDS_SEMANTIC_REVIEW`，没有覆盖或改写旧 `READY` 报告。本目录的图示不证明旧训练缓存已经切换到 v4。

`geometry_audit_final.json` 是最终正文与官方 3D 的统计；`surface_projection_proof.json` 是具体投影、肩轴、脚高度证据。`three_d_counterexamples/` 与 `foot_counterexamples/` 是从当前库新建的反例面板。`scripts/audit_v4_geometry_binding_20261030.py`、`audit_v4_surface_projection_20261030.py`、`audit_v4_live_panels_20261030.py` 位于本实验 scripts，输入只读，复现不会调用模型。
