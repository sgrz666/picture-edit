# output 目录说明

**路径**: `output`

## 1. 目录定位与职责

任务流水线执行产物与自动报告生成根目录。

**工程定位**: 存放多阶段自动生成流水线的中间产物与最终交付文档。

## 2. 目录结构与内容汇总

### 子文件夹

- **`pei2i_20261008/`**: 该子目录下的专门功能模块或产物。
- **`sr/`**: Kandinsky ImageSR 2.0 ×2 超分产物，3 张 architecture/agent/plugin 图（creativity=8，2026-12-09）。该试验对比 Bicubic 后未集成超分，结论见 `experiments/10.local-sr-preprocessing/README.md`。
- **`q4km_hand_prompt_report/`**: q4km 手部描述驱动的 Qwen 提示词工程汇报，6 样本的目标姿态参考图与生成图、完整提示词、HTML/MD 版面。

### 文件概览

- `README.md` — 本目录说明。子目录各自带 README 或说明文件。

## 3. 使用与关联说明

- 更多全局架构说明与模型演进路线请参阅根目录 [README.md](../README.md) 或 [docs/PROJECT_STRUCTURE_20261003.md](../docs/PROJECT_STRUCTURE_20261003.md)。
- 本目录下的所有文件均遵循项目统一的代码风格与数据管理规范。
