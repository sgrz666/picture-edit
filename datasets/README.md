# datasets/ —— 训练与评测数据集工作区

> **核心原则**：
> 1. 本目录为人物姿态编辑系统的数据集工作区，实体与软链接并存。
> 2. 大体积、不可再生的官方原始数据（463GB+）存放于独立数据盘 `/data/shangguanrz/pic-edit-datasets/`，以软链接接入本目录。
> 3. 项目自产的处理切片、几何条件包与配对清单留在仓库实体目录，被训练脚本直接引用。

---

## 一、数据集资产目录导航与物理落点

| 数据集条目 | 形态 | 物理落点 (`/data/shangguanrz/` 或本地) | 体积 | 任务定位与内容描述 | 关联模块 |
|---|---|---|---|---|---|
| `TikTokDataset/` | 软链 | `/data/shangguanrz/pic-edit-datasets/TikTokDataset` | 105 GB | 单人全身舞蹈动作主线数据集（抽帧 48G + 3D 资产 39G + v3 构建清单 761M） | `src/data/tiktok_dataset.py`, `scripts/train/run_qwen21_v5_fixedpair.py` |
| `Hi4D-origin/` | 软链 | `/data/shangguanrz/pic-edit-datasets/Hi4D-origin` | 359 GB | Hi4D 官方原始 32 个压缩分包（`pair00_1.tar.gz` ~ `pair28.tar.gz`），保持未解压 | 原始备份 |
| `Hi4D_pilot_v1/` | 实体 | `datasets/Hi4D_pilot_v1/` | 2.5 GB | Hi4D 双人交互 Pilot 定稿切片：SMPL-X 配准几何标注、512 条件资产与配对清单 | `src/data/`, `workflow-multiple/` |
| `iPER/` | 实体 | `datasets/iPER/` | 12 GB | 国际动作驱动基准数据集：包含 `raw_1024`、`sampled_6src64tgt` 评测集与 `assets_512` 条件包 | `src/data/base_dataset.py`, `scripts/train/train_iper_*` |
| `3dpw_single_final_v2/` | 实体 | `datasets/3dpw_single_final_v2/` | 1.1 GB | 户外极限大角度旋转与遮挡评测集：60 组极限动作评测对与五路对齐条件 | `scripts/eval/` |
| `champ_motions_example/`| 实体 | `datasets/champ_motions_example/`| 180 MB | CHAMP 官方动作驱动序列库（只含姿态运动，不含图像配对） | `third_party/champ_guidance/` |
| `iPER_sample/` | 实体 | `datasets/iPER_sample/` | 45 MB | iPER 最小样例切片，专供本地/CI 冒烟与格式契约核对 | 冒烟测试 |
| `HIA/` (外部) | 数据盘 | `/data/shangguanrz/HIA/` | 动态 | Human Interaction Assets：高精度双人交互紧密接触切片与手脸质检集 | `docs/superpowers/plans/2026-10-26-hia-*` |
| `dataset_samples/` (外部) | 数据盘 | `/data/shangguanrz/dataset_samples/` | 7.0 GB | 调研候选数据集切片（DNA-Rendering, Freeman, MVHumanNet, HumanVid 等） | 调研选型 |

---

## 二、数据集层级与调用关系

1. **训练与数据加载**：
   - 数据加载器位于 [`src/data/`](../src/data/)（`tiktok_dataset.py`, `base_dataset.py`, `augmentation.py`）。
   - 离线特征提取与清洗脚本位于 [`scripts/data/`](../scripts/data/)（如 `prepare_qwen21_fixedpair_v5.py`, `assemble_qwen21_fixedpair_v5.py`）。
2. **软链一致性保证**：
   - 换机器或环境重置时，仅需更新本目录指向 `/data/shangguanrz/` 的软链接，清单文件中的路径将自动无缝映射，禁止直接改写清单内的绝对路径。

---

## 三、小红书数据集规模（2026-12-08 审计）

小红书配对分三层口径，**互不相等、不可混用**：原始采集全集 → 来源目录 `pairs-final` → 去重入库 `datasets/`。审计脚本 [`scripts/audit/audit_xhs_pair_scale.py`](../scripts/audit/audit_xhs_pair_scale.py)（只读，按 `pair_*`/`vpair_*` 目录计数，跨目录有重复）。

### 3.1 入库数据集（去重、可直接训练）

| 目录 | 定位 | 总配对数 | 图数（唯一帧） | 来源 notes/videos |
|---|---|---:|---:|---:|
| `xiaohongshu(single)` | 单人 SFT | 6,108 | 2,614 | 567 |
| `xiaohongshu(single-rl)` | 单人 RL | 9,128 | 3,273 | 625 |
| `xiaohongshu(two)` | 双人 SFT | 4,383 | 1,837 | 284 |
| `xiaohongshu(two-rl)` | 双人 RL | 4,847 | 1,928 | 292 |
| **合计** | — | **24,466** | **9,652** | **1,768** |

- 两组 RL 均为对应 SFT 的超集：单人净增 3,020 对 / 659 图 / 58 notes/videos；双人净增 464 对 / 91 图 / 8 notes/videos。
- 实体落点：`/data/shangguanrz/datasets/` 下 `xiaohongshu(single-rl)`、`xiaohongshu(two)`、`xiaohognshu(two-rl)`（目录名 `xiaohognshu` 为历史拼写，未改）；`xiaohongshu(single)` 已并入 `xiaohongshu(single-rl)`，不再单独落盘。

### 3.2 原始采集全集（来源 `pairs-final` 目录，含跨目录重复）

对 `author/1`–`7`、`raw-picures/pic-v4|v5`、`raw-vedio/vedios-v1|v2`、`two-man-data` 的所有 sft/rl 子目录逐目录计数；配对数为目录数（同一 pair 可能在不同来源重复出现），唯一图与来源笔记数按维度内去重。

| 维度 | 来源 | 配对目录数 | 唯一图 | 来源 notes/videos |
|---|---|---:|---:|---:|
| 单人 SFT | 作者 1/2/4/5/6/7 + pic-v4/v5 + vedios-v1/v2 | 8,004 | 9,554 | 1,698 |
| 单人 RL | 同上 rl 分支 | 14,826 | 14,883 | 2,095 |
| 双人 SFT | 作者 1–7 + pic-v5 + two-man-data | 3,365 | 2,884 | 393 |
| 双人 RL | 作者 1–7 + pic-v5 | 4,933 | 3,898 | 505 |
| **合计** | — | **31,128** | **31,219** | **4,691** |

未计入上表的独立来源：`oneman/pairs-final` 1,307 对 / 1,241 图 / 198 notes；`pic-v6/pairs` 1,877 图（2,499 对已于 12-08 并入 `two-rl`）；`pic-v7/pairs` 1,263 图（用户明确不处理）。RL 分支是全量并集、已含对应 SFT，不能与 SFT 相加当作唯一配对总数。

### 3.3 两套口径为何差这么多

- 3.1 的 24,466 对是**去重入库**后的规模；3.2 的 31,128 对是**原始目录计数**，同一图对在多个作者/版本/视频来源中重复出现，且 RL 分支重复计入了 SFT。
- 远端各目录 `pairs/summary.json` 是第三个快照（截至 12-08：`single-rl` 10,882 对 / 7,238 帧 / 1,324 notes；`two-rl` 4,977 对 / 3,557 帧 / 310 notes，含 pic-v6 合并 2,499 对），与 3.1 的 9,128 / 4,847 口径不同。
- 引用规模时必须写明是哪一层口径 + 快照日期；训练实际可用量以 3.1 为准。
