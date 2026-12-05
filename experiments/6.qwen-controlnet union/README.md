# 6.qwen-controlnet union —— Qwen 2.1 ControlNet Union 控制实验族

## 1. 实验目的

本目录是仓库的**第 6 实验族**，专门用于阿里开源 **Qwen-Image-2.1-Fun-Controlnet-Union**（多合一多条件控制网络）的迁移、适配、LoRA 微调以及人物动作编辑流水线集成。
验证 ControlNet Union 单模型在骨架姿态（OpenPose）、深度图（Depth）与重绘遮罩（Inpaint）等多条件联合作用下，能否兼顾动作准确度与源人物外观/面部身份的一致性。

## 2. 规范与准则（只放代码，模型软链加载）

根据项目红线与用户要求：
1. **只放代码**：本目录下只保留纯 Python 源码、训练/推理脚本、配置清单（json/yaml）以及测试用例。大文件严禁直接提交。
2. **模型软链接加载**：基座模型与 Union 控制权重统一通过 `models/` 软链接索引自宿主机独立数据盘 `/data/shangguanrz/`，零存储拷贝。
3. **数据与产物解耦**：大数据集（Hi4D、TikTok）与训练产生的大型 Checkpoint、运行缓存均通过软链落盘至数据盘对应的工作区，不侵占系统盘空间。
4. **源码上游与审计完整**：官方 VideoX-Fun 上游源码、SAFETERNSORS Header 只读审计证据全量就位。

## 3. 族内全景目录与资产结构

```
experiments/6.qwen-controlnet union/
├── README.md                              # 本说明文档（族级总索引）
│
├── models/                                # 统一模型软链接中心（零物理存储占用）
│   ├── Qwen-Image-2.1 -> /data/shangguanrz/pic-edit-models/Qwen-Image-2.1
│   ├── Qwen-Image-2.1-Fun-Controlnet-Union -> /data/shangguanrz/.../Qwen-Image-2.1-Fun-Controlnet-Union
│   └── Qwen-Image-2.1-Fun-Controlnet-Union.safetensors -> ... (7.1 GB 官方单权重)
│
├── source/                                # 官方上游源码中心
│   └── VideoX-Fun -> /data/shangguanrz/.../source/VideoX-Fun (阿里 PAI 官方依赖库)
│
├── audit_evidence -> /data/shangguanrz/pic-edit-research/qwen21_controlnet_transfer_20261015_005429
│                                          # 180 键权重 Header 与环境只读审计证据
│
├── qwen21_union_migration_v1/             # 【实验 1】官方 ControlNet Union 原生迁移与验证
│   ├── README.md                          # 官方复现与小样本接入评测报告
│   ├── scripts/                           # 官方推理与契约门禁代码（01_bootstrap.sh ~ 21_probe.py）
│   ├── input/                             # 6 组典型人物测试配对
│   ├── output/                            # 评测出图与指标汇总
│   ├── models -> ../models                # 共享模型软链
│   ├── source/VideoX-Fun -> ../../source/VideoX-Fun # 源码依赖软链
│   └── report/                            # METRICS.md 详细得分
│
└── qwen21_union_dataset_adaptation_v1/    # 【实验 2】多数据集 LoRA 训练与适配微调
    ├── README.md                          # 严格确定性训练与四组消融实验规范
    ├── conftest.py                        # pytest 配置
    ├── src/                               # 核心适配模块（网络、数据集、geometry）
    ├── tests/                             # 14 个工程与契约门禁测试用例（全部 117 pass）
    ├── devtests/                          # 阶段性数据构建、验证与流水线开发脚本
    ├── configs/                           # protocol.json 协议清单
    ├── scripts/                           # run.py、execute.py 自动化执行入口
    ├── models -> ../models                # 共享模型软链
    ├── data -> .../data                   # 数据集切片软链
    ├── runs -> .../runs                   # 训练产物软链
    ├── cache -> .../cache                 # 条件特征缓存软链
    ├── initialization -> .../initialization # 初始 LoRA 矩阵软链 (88MB)
    ├── queues -> .../queues               # 事件队列日志软链
    ├── report -> .../report               # 评估报告软链
    └── audit -> .../audit                 # 运行期签名与审计软链
```

## 4. 关键结论与实测数据

1. **官方权重完整性**：
   - 官方单文件 `Qwen-Image-2.1-Fun-Controlnet-Union.safetensors` 体积 7,550,979,904 字节（7.1 GB），180 个键审计 100% 通过；
   - 在纯文生图模式下（无参考图），OpenPose 姿态与 Depth 控制 100% 有效响应；但在图生图/人物编辑模式下，由于官方未开源图像编码条件，若直接拼接参考图会导致画质劣化，必须引入输入适配层。
2. **多数据集 LoRA 训练与工程门禁**：
   - 在 iPER、TikTok、Hi4D 混合数据集上冻结基座与原始 Union，仅训练 130 个 Linear 的 LoRA 矩阵（23.2M 参数）；
   - 在严格锁定随机种子与确定性算法下，CPU/工程契约测试 **117 项全部通过**；
   - 验证了 `union_lora_joint`（全序列更新）与 `union_lora_target`（仅目标残差注入）两种策略的有效性。

## 5. 与其他实验的关系

- **上游**：承接 `pic-edit-models/Qwen-Image-2.1`（基座）与阿里 PAI / VideoX-Fun 官方 ControlNet Union 架构。
- **与旧实验的关系**：
  - `qwen21_union_migration_v1` 原位于 `2.qwen-test/`，现已整体迁移至本目录，并在 `2.qwen-test/` 保留软链接以兼容旧脚本；
  - `qwen21_union_dataset_adaptation_v1` 将数据盘上的实验代码规范沉淀入主仓库，实现代码受 Git 管理、数据与权重走软链；
- **下游与应用**：为 `workflow/` 动作迁移流水线提供即插即用的 ControlNet 控制后端。

---

## 6. 快速运行与复现指南

### 进入环境
```bash
# 激活 Qwen2.1 专用环境
source /home/shangguanrz/nihaochen/envs/qwen21/bin/activate
```

### 运行实验 1（原生小样本验证）
```bash
cd "/home/shangguanrz/project/pic-edit/experiments/6.qwen-controlnet union/qwen21_union_migration_v1"
python scripts/06_contract_gate.py
```

### 运行实验 2（自动化契约测试）
```bash
cd "/home/shangguanrz/project/pic-edit/experiments/6.qwen-controlnet union/qwen21_union_dataset_adaptation_v1"
python -m pytest tests/test_qwen21_union_*.py -q -m 'not gpu'
```
