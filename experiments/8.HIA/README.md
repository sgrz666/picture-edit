# 8.HIA —— Human Interaction Assets 几何修复与手脸精炼实验族

本目录归档高精度双人交互数据集（HIA）的流水线构建、几何修复与手脸精炼实验。

## 里面有什么

- `hia_dataset_v2_20261026/`：HIA v2 数据集流水线构建、多轮筛选与展示图板。
- `hia_person_pair_v3_20261103/`：HIA v3 双人配对数据集构建流水线（膝盖以上/单手/无糊手帧级门 + 密集抽帧 + 去重配对；2026-11-21 自 experiments 根目录归入）。
- `hia_geometry_repair_20261031/`：HIA 几何修复验证实验（结合 Sapiens2 人体解析与 SMPL-X 骨架重建）。
- `smplx_wilor_emica_refinement_20261101/`：SMPLest-X + WiLoR + EMICA 多模型协同高精度手脸网格精炼实验流水线。
