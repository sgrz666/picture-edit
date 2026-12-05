# SMPLest-X + WiLoR + EMICA 多模型协同单人姿态几何精炼实验

## 1. 实验目的
验证以 **SMPLest-X-Huge** (~0.6B) 估计的全局人体网格为几何基底，引入 **WiLoR** (~0.64B, ViT-Huge + RefineNet) 进行手部高分辨率姿态精修，引入 **EMICA** (~0.05B, ResNet50 + FLAME) 进行面部表情精修，并通过 **Stage 3 统一 SMPL-X 优化** 将局部高精度姿态约束回传至统一 SMPL-X 参数空间，最终由 `nvdiffrast` 微分光栅化出高质量 Metric Depth、Surface Normal 及 3D DWPose-134。

---

## 2. 目录结构与使用说明

```
experiments/smplx_wilor_emica_refinement_20261101/
├── README.md                          # 本实验文档与结论
├── scripts/
│   ├── pipeline.py                    # UnifiedSMPLXRefiner 核心精炼流水线与类封装
│   └── batch_evaluate.py              # 6 个 showcase 样本评测与指标统计脚本
├── report/
│   └── refinement_metrics.json        # 6 个样本定量位移、推理耗时与显存消耗指标
└── output/images -> /data/shangguanrz/pic-edit-experiments/smplx_wilor_emica_refinement_20261101/images/
```

### 运行方式
```bash
conda activate smplestx_bw
python /home/shangguanrz/project/pic-edit/experiments/smplx_wilor_emica_refinement_20261101/scripts/batch_evaluate.py
```
产物存放于持久存储盘：
`/data/shangguanrz/pic-edit-experiments/smplx_wilor_emica_refinement_20261101/images/`

历史版本产物（bug 存证，勿删）：
- `images_v1_flipped/`：v1，渲染上下颠倒 + 法线灰底 + 全身畸变（见 §3.3 bug 台账 1/2/3/5）。
- `images_v2_jaw_injection/`：v2，颠倒已修复但 EMICA jaw 切片错误导致全部样本嘴部被强开 ~34°（§3.3 bug 台账 4）。

---

## 3. 关键实测数据与核心结论（v3，2026-11-01 修复后）

### 3.1 显存占用与推理耗时（RTX 6000D 85GB）

| 模块 / 阶段 | 参数量 | 单样本稳态耗时 | 显存峰值 | 核心产出 |
|---|---|---|---|---|
| **WiLoR 手部精修** | 640.83 M | ~72 ms | ~2.5 GB | 左右手 45D 姿态角、MANO 778 顶点网格 |
| **EMICA 面部估计** | 51.40 M | ~10 ms | ~0.3 GB | 100D FLAME 表情向量（jaw 注入默认关闭，见 §3.3-4） |
| **Stage 3 统一优化** | N/A (35 iters) | ~980 ms | ~0.5 GB | 统一 SMPL-X 全身与四肢协同位姿 |
| **nvdiffrast 光栅化** | N/A | ~28 ms | ~0.2 GB | 1080×1920 法线图与度量深度图 |
| **DWPose-134 骨架渲染** | N/A | ~6 ms | — | 134 关键点彩色骨架图 |
| **整体精炼流水线** | **~0.69B 辅助模型** | **~1.1 s** | **3.57 GB** | 统一 SMPL-X 参数与多模态控制图 |

### 3.2 几何精度（Showcase 6 样本，v3 实测）

修复后的位移量处于物理合理区间（v1 的"476mm 手部修正"实为坐标系 bug 造成的全身畸变，见 §3.3）：

| 指标 | 6 样本范围 | 说明 |
|---|---|---|
| 左手网格位移修正 | **1.5 ~ 33.3 mm** | WiLoR 45D 手指角注入 + 先验约束 |
| 右手网格位移修正 | **17.2 ~ 39.5 mm** | 同上 |
| 面部顶点位移 | **1.6 ~ 2.5 mm** | 仅 EMICA expression 前 10 维注入（jaw 保留 SMPLest-X） |
| 全身网格平均位移 | **3.4 ~ 6.8 mm** | 躯干由重投影 + body prior 锚定，保持稳定 |
| 全身网格最大位移 | **46 ~ 120 mm** | 集中在指尖/面部局部 |

- 手指关节较 SMPLest-X 基线呈现更自然的弯曲（基线手指扁平、僵直），目检 `*_rhand_closeup.png`。
- 全身 6 样本重投影一致，无四肢断裂、手腕畸变或整体翻转。

### 3.3 bug 台账（2026-11-01 修复记录，重要）

1. **渲染上下颠倒（v1 主诉）**：`rasterize_geometry` 漏了冻结渲染器的 `torch.flip(dims=[0])`。nvdiffrast 遵循 OpenGL 底朝上内存序（`build_iper_assets_512_nvdiffrast.py` 明确注释并在 depth/mask/normal 上翻转回图像序），精炼版漏翻 → 法线/深度整体倒置。已修。
2. **法线背景灰 128**：背景清零写在 `0.5x+0.5` 编码之前，背景 0 被编码成 0.5→128 灰。冻结版是编码后置 0（黑底）。已修。
3. **重投影参考坐标系错误**：`joint_proj_model` 是 SMPLest-X 内部 **12×16 裁剪网格坐标**（实测范围 2.3~14.1），被当成原始图像像素（0~1920）与投影比较，产生垃圾梯度把全身拉歪（v1 全身平均位移高达 241~308mm）。已按冻结渲染器的换算式 `pixel = princpt - crop_size/2 + grid/[12,16]*crop_size` 转换，并把保存的 `joint_proj_model` 转回网格空间（schema 兼容），另存像素版 `joint_proj_2d_px` 供渲染。
4. **EMICA deca 头切片错误**：86 维输出无官方切分（standalone 配置为 shape300+exp100+jaw3+global3=406，不符）。探针显示 `[53:56]` 幅值 2.2~5.5 rad 且随头部朝向变化、`[56:60]` 形似相机参数——把 `[53:56]` 当 jaw 注入使所有样本嘴部被强开 ~34°（`images_v2_jaw_injection/` 存证）。已默认关闭 jaw 注入（`use_emica_jaw=False`，flag 留口），jaw 保留 SMPLest-X 值。
5. **编码器输出未限幅**：EMICA expression 原始值 |max| 达 6.45，已加 `clamp(±3)`，jaw 端 `clamp(±0.6)`，并在优化每步后重新限幅。
6. **数值探针佐证**：官方 `smplx` 包与 SMPLest-X vendored 层用同一组参数重建 mesh 与 `mesh_cam` 最大差 4e-6——重建层无问题，排除早期怀疑对象。

### 3.4 待办（P0）
- 接入官方 **EmicaPredictor** 包装（FLAME code decomposition、正确的 pose=[global,jaw] 切分与 `aa` 表示），恢复 jaw/global 注入并用闭嘴样本回归验证。
- EMICA 100D FLAME 表情 → SMPL-X 10D 表情做**子空间投影**（当前取前 10 维，两个基不完全同构）。

---

## 4. 与其他实验的关系
- **上游**：`datasets/HIA_processed_v2_full_20261027/showcase/`（由冻结几何流水线 `hia_geometry_training_20261029` 产出）。
- **下游**：
  1. 为 `workflow/runs/` 提供高精度 3D 手部与面部法线、深度条件输入。
  2. 为 Qwen-Image-2.1 单人/双人扩散模型的 Pose ControlNet / Adapter 训练提供优质几何真值。
- **替代关系**：相比单纯使用 2D Sapiens 拟合反向推导 3D，本方案直接在 3D 参数空间（MANO + FLAME）注入原生拓扑结构，几何连续性显著更优。
