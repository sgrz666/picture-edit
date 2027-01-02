# docs/ —— 设计规范、迁移记录与规划索引

`docs/` 是 pic-edit 的**设计规范与演进记录层**，收纳面向项目自身的架构说明、训练计划、运维迁移执行记录与工程规格方案。

---

## 一、核心文档导航总表

| 文档名称 | 主题与核心内容 | 归档日期 | 适用技术线 / 场景 |
|---|---|---|---|
| [Glimmer 使用 HAD 官方逐手等级](superpowers/plans/2027-01-02-glimmer-had-original.md) | 当前执行计划。已锁定 960 个训练手位和 120 个开发手位，列出评测反例、单卡训练与历史回归要求 | 2027-01-02 | 手部视觉评测 / 官方标注 |
| [Glimmer × HAD 第二关逐手盲审](superpowers/plans/2027-01-02-glimmer-had-review.md) | 复验第二版 60 组候选，列明人工定标、异常框交叠和开发集排重的检查方法 | 2027-01-02 | 手部视觉评测 / 数据准备 |
| [Glimmer 用 HAD 识别手部结构缺陷](superpowers/plans/2027-01-01-glimmer-had-hand-sft.md) | 交给数据、训练和评测执行方的计划，含 sg 数据路径、盲审分工、单卡 20 步试跑与 50 步正式对照的验收条件 | 2027-01-01 | 手部视觉评测 / SFT 计划 |
| [Glimmer 手部缺陷识别与 Q8 微调](Glimmer手部缺陷识别与Q8微调调研_20261231.md) | 核对现有 Q8_0 权重和官方 LoRA 入口，复算 7 个严重漏检及 AbHuman、HAD 手框数量，说明真实手反例和测试集怎么选 | 2026-12-31 | 手部视觉评测 / SFT 准备 |
| [双人手部 LoRA 与 Spatial DiffusionNFT](双人手部LoRA与Spatial_DiffusionNFT_20261227.md) | 复查 100 对训练条件、手部 C 组的 5 次更新和 160 个手位的 Gemini 评分，比较手区监督、可切换 LoRA 与接触 Adapter | 2026-12-27 | Qwen-Image-2.1 / 双人训练 |
| [Qwen 2.1 怎样画好手和手部交互](Qwen21_手部生成与交互训练路线_20261227.md) | 从 107 组同手位比较筛出 30 组待复审对照，实测腕距评分的盲点，给出牵手、搭肩和握物的数据与四组实验 | 2026-12-27 | Qwen-Image-2.1 / 手部生成与交互 |
| [单只生成手的质量和畸形怎么评](生成手部质量与畸形评测调研_20261226.md) · [逐手盲评表](单手视觉质量盲评表_20261226.md) | 对照手部专用模型和通用缺陷检测论文，复核 160 个手位，将可见性、解剖缺陷和画质分开评分 | 2026-12-26 | 无参考手部质量评测 |
| [双人姿态编辑里的畸形手，值得再加一个 Adapter 吗？](手部生成与畸形控制调研_20261226.md) | 复算 180 张分支消融、57 对留出和 66 只手的修复记录，区分手势与解剖缺陷，给出 Body 和 Hand 四组对照 | 2026-12-26 | Qwen 2.1 / Contact Hand V3 / 语义 RL |
| [Gemini 组评接入 DiffusionNFT 与 Spatial NFT 整改清单](双人Gemini组评接入DiffusionNFT与SpatialNFT整改清单_20261226.md) | 真实评分接入、六组配置防错、逐位置校准与停机、单组八张隔离验收 | 2026-12-26 | 双人语义 RL |
| [双人 V3 手脸异常模型下载与离线评测任务书](双人V3手脸异常模型下载与离线评测任务书_20261225.md) | 权重版本与校验值、16 图先导、80 图分项对照、独立留出验收 | 2026-12-25 | 双人 V3 离线评分 |
| [双人 V3 手脸异常检测模型调研](双人V3手脸异常检测模型调研_20261225.md) | 对比 MagicAssessor、HADM 和 SDG，复核 16 张图的漏检与 40 张图的身份排序 | 2026-12-25 | 双人 V3 离线评分 |
| [双人姿态编辑能否只训练人脸身份](Qwen21_FaceID_调研与验证_20261219.md) | 复核 4 对验证样本的 44 张图，比较原生 FaceID 和 Mayradai 双 LoRA，整理逐人身份与姿态保持的论文及实验设计 | 2026-12-19 | Qwen 2.1 / Native V9.1.1 |
| [`模型跨盘迁移执行记录_20261025.md`](模型跨盘迁移执行记录_20261025.md) | **根盘空间危机解决方案与模型跨盘迁移**<br>将 8 组大模型/数据（54GB）从 `/` 迁移至 `/data/shangguanrz/`，原位软链回填，双端逐文件 SHA256 全等 | 2026-10-25 | 基础设施与环境维护 |
| [`远端空间清理执行记录_20261025.md`](远端空间清理执行记录_20261025.md) | **远端系统盘 A 组空间安全清理记录**<br>冒烟残渣清理、字节码缓存清理，根盘可用空间恢复至 31GB | 2026-10-25 | 基础设施与环境维护 |
| [`Qwen21_V5固定样本结果报告工具_20261026.md`](Qwen21_V5固定样本结果报告工具_20261026.md) | **V5 固定样本实验结果报告工具与指南**<br>只读核对训练谱系、只读证据包导出、单文件 HTML 构建与离线 PDF 渲染规范 | 2026-10-26 | [`scripts/reports/`](../scripts/reports/README.md) |
| [`Qwen21_V5双人双源训练与使用说明_20261026.md`](Qwen21_V5双人双源训练与使用说明_20261026.md) | **Qwen 2.1 Native V5 双人双源训练与使用规范**<br>双源独立编码、五图协议输入、接触约束与损失配置 | 2026-10-26 | [`src/pose_control/qwen21_full/native_v5/`](../src/pose_control/qwen21_full/native_v5/) |
| [`Qwen2.1_项目框架总览_20261015.md`](Qwen2.1_项目框架总览_20261015.md) | 项目现行核心框架、各模块契约与端到端流水线总览 | 2026-10-15 | 全局框架参考 |
| [`Qwen21_双人Adapter适配性与实验调查报告_20261017.md`](Qwen21_双人Adapter适配性与实验调查报告_20261017.md) | 远端 `4.two man ` 实验深度调查，Adapter 架构适配性与 SOTA 双人方案对比调研 | 2026-10-17 | 双人控制技术线 |
| [`空间清理审计与清单_20261017.md`](空间清理审计与清单_20261017.md) | 2026-10-17 远端根盘空间释放（+126GB）与权重迁移对账审计 | 2026-10-17 | 历史清理记录 |
| [`workflow_multiple_设计_20261013.md`](workflow_multiple_设计_20261013.md) | `workflow-multiple/`（双人姿态编辑与交互迁移）设计记录与一期状态 | 2026-10-13 | [`workflow-multiple/`](../workflow-multiple/README.md) |
| [`workflow_PE蒸馏到Qwen3VL任务分支_20261015.md`](workflow_PE蒸馏到Qwen3VL任务分支_20261015.md) | workflow PE-I2I 蒸馏与小模型选型调研 | 2026-10-15 | 提示词流水线 |
| [`workflow_PE_I2I量化选型_GGUF社区权重评估_20261014.md`](workflow_PE_I2I量化选型_GGUF社区权重评估_20261014.md) | GGUF 社区量化评估报告 | 2026-10-14 | 推理加速与量化 |
| [`workflow_PE重写成本_量化与蒸馏调研_20261014.md`](workflow_PE重写成本_量化与蒸馏调研_20261014.md) | 提示词重写低延迟优化与成本测算 | 2026-10-14 | 推理优化 |
| [`workflow_无GT定量评测调研_20261013.md`](workflow_无GT定量评测调研_20261013.md) | 单人 workflow 无 GT 定量评测多轴指标体系 | 2026-10-13 | 评测指标设计 |
| [`workflow审查与整改_20261012.md`](workflow审查与整改_20261012.md) | workflow 流水线规范审查与整改记录 | 2026-10-12 | 流水线整改 |
| [`tiktok_qwen21_full_training.md`](tiktok_qwen21_full_training.md) | TikTok 数据集及 Qwen 2.1 全量训练规范 | 2026-10-03 | 训练规范 |
| [`qwen21_hi4d_dual.md`](qwen21_hi4d_dual.md) | Qwen-Image-2.1 双人主体控制说明 | 2026-09-29 | 双人控制规范 |
| [`FEISHU_CLI_GUIDE.md`](FEISHU_CLI_GUIDE.md) | **飞书 CLI（`lark-cli`）登录与文档读写说明**<br>本机 `1.0.101` DPoP 凭据复用、版本避坑、`--as user` 读写与 DocxXML 校验规范 | 2026-12-19 | 文档汇报与协作 |

---

## 二、专项子目录导航

- [`superpowers/`](superpowers/README.md)：工程规划与设计规格层：
  - `plans/2026-10-26-hia-face-hand-dataset.md`：HIA 双人手脸高质量子集构建计划。
  - `plans/2026-10-26-hia-scaled-v2.md`：HIA 规模化数据集扩展方案。
  - [`specs/2026-11-03-hia-full-geometry-repair-design.md`](superpowers/specs/2026-11-03-hia-full-geometry-repair-design.md)：HIA 全量几何修复的执行顺序、质量分流与验收方案。
- [`experiments/`](experiments/README.md)：实验专项说明与交接 runbook（BFS Body+Face 联合实验总结与历史操作记录）。
