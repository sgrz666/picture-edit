# EXP-06 · 真实视频的 SMPL-X 身体姿态分布

## 实验目的

用 Flow Matching 估计真实视频中身体姿态的联合分布。先用已有 SMPLest-X 把单人帧转换为 21 个非根身体关节的局部轴角，共 63 维。再用训练视频组的向量估计密度，给留出组的姿态打似然分，也可从高斯噪声生成新的姿态向量。每个生成样本是一帧，渲染时采用共同的中性体型、根朝向、手部与表情。

[中文流程图](output/workflow-diagram-20261211-v1/exp06-workflow-zh.png)标出六步的输入和输出。每维 NLL 用留出姿态反向积分计算，SW1 比较生成姿态与留出姿态。[可编辑 Draw.io 文件](output/workflow-diagram-20261211-v1/exp06-workflow-zh.drawio)

## 一帧怎样变成 63 维向量

[拟合过程三联图](output/fit-example-20261211-v2/fit-example.png)使用 TikTok 序列 `00303` 中编号为 `0098` 的帧。左为 604×1080 原图，中间把该帧已拟合的 10,475 个 SMPL-X 顶点投回原图，右侧只用同一个 `body_pose` 解码中性网格。左图的原始归档与拟合入口保存的 PNG 的 RGB 像素完全一致。彩色网格可见抬膝的整体形态，也可看到脚和鞋轮廓间的偏差。

SMPLest-X 先做人形检测及裁剪，用预训练的 `smplest_x_h` 预测身体姿态、根朝向、体型和相机等参数。使用保存的相机坐标顶点、原图有效焦距与主点做针孔投影。随后只取 `body_pose` 的 21 组局部轴角，舍弃画面和其他参数，得到密度模型所需的向量。此例为同数据集的独立历史拟合展示。其向量与冻结库中最近的测试向量相差 0.00572 rad/坐标（RMSE），正式分组结果继续以冻结库为准。[原帧、拟合及相机指纹](output/fit-example-20261211-v2/fit_example_manifest.json)

## 数据与模型

使用 TikTok v3 固化清单 `TikTok_v3/manifests/usable_frame_pool_split.jsonl`，按其中的 `source_video_group` 做互斥检查。已存在的 SMPLest-X `params.pt` 为真实视频帧的单目回归参数。脚本逐帧核对 `frame_map.json`，只提取 `body_pose`，将姿态统一到各关节的主值轴角。该清单沿用历史帧筛选，EXP-06 的旋转指标直接由 SMPL-X 参数计算。

| 划分 | 帧数 | 序列数 | 来源视频组 |
| --- | ---: | ---: | ---: |
| 训练 | 5,524 | 229 | 20 |
| 验证 | 682 | 28 | 3 |
| 测试 | 703 | 29 | 3 |

本次数据无非有限值、无跨划分重复姿态、无主值重参数化。留出结果评估的是该估计器和筛选条件下的舞蹈帧分布，数据没有独立身份标注。测试组的帧数为 123、56 和 524，需同时阅读逐组指标。

MLP 和反向 ODE 复用 EXP-01，RealNVP 和对角协方差 GMM 复用 EXP-02 至 EXP-05 的实现。另加带轻度 ridge 的全协方差 Gaussian。各模型使用相同训练数据，训练集标准化后拟合并在原始弧度坐标评价。Flow Matching 与 RealNVP 均以五个固定种子从随机初始化训练，每次 2,400 次更新、batch size 256。采样和反向似然使用 32 步 RK4，反向散度用 SiLU MLP 的精确 Jacobian 迹。每个 Flow Matching 权重落盘后严格回读，再用于评测。

## 正式结果

| 方法 | 留出 NLL（nat/维） | 三组等权 NLL（nat/维） | Sliced W1（弧度） | 最近训练姿态距离超阈比例 |
| --- | ---: | ---: | ---: | ---: |
| Flow Matching | −2.0436 ± 0.0054 | −2.1499 | 0.01883 | 0.23% |
| 全协方差 Gaussian | −1.8811 | −1.9731 | 0.02092 | 0.51% |
| RealNVP | −1.6097 ± 0.0868 | −1.8933 | 0.02335 | 0.11% |
| 对角协方差 GMM | −1.4625 ± 0.0072 | −1.5640 | 0.02122 | 3.24% |

NLL 按帧加权，“±”为种子间样本标准差。NLL 基于弧度坐标的连续密度，数值可以为负。三个测试组上，FM 相对全协方差 Gaussian 分别降低 0.1382、0.2311、0.1608 nat/维，等权汇总也保留这一结果。测试仅有三个且大小不均的来源组，按组 bootstrap 只作描述，逐组值在 JSON 中可复算。

姿态距离用 21 个关节旋转的 SO(3) 测地角求均方根，再取到所有训练姿态的最小值。阈值是独立验证帧最近距离的第 95 百分位（14.74°），实际留出帧超阈比例为 0.43%。低超阈比例也可能反映样本集中。FM 的协方差相对 Frobenius 误差为 0.398，全协方差 Gaussian 为 0.365，说明密度指标和二阶矩给出不同信息。各方法所有已评估姿态都处于主值轴角范围。按固定规则展示的 20 个姿态全部解码为有限顶点的中性网格，每个含 10,475 个顶点。网格和经验旋转距离用于诊断，动作连贯性、解剖合理性与自穿插仍需专门评估。

五个种子的精确迹与 autograd 抽核最大绝对差为 $1.53\times10^{-5}$。每个种子在 48 个验证点上加密至 64 步 RK4，32/64 步的每维对数密度平均绝对差均低于 $1.6\times10^{-7}$。正式结果见 [JSON](output/main-20261201-v1/results.json)、[指标图](output/main-20261201-v1/metrics.png)和[网格样本](output/main-20261201-v1/pose-mesh-grid.png)。

## 五折视频组交叉验证

将同一冻结数据中的 26 个来源视频组按组分入五折。折内目标帧分别为 1,411、1,382、1,377、1,373 和 1,366，组数为 6、5、5、5、5。每次用一折测试、下一折验证、其余训练。每折从随机初始化重训原定五个种子，FM 和 RealNVP 每次 2,400 次更新。6,909 帧均恰好贡献一次折外测试。

| 方法 | 按帧汇总折外 NLL（nat/维） | 26 组等权 NLL（nat/维） |
| --- | ---: | ---: |
| Flow Matching | −1.9760 | −1.9974 |
| 全协方差 Gaussian | −1.8294 | −1.8409 |
| 对角协方差 GMM | −1.4404 | −1.4540 |
| RealNVP | +0.0740 | +0.1219 |

FM 在五折及 26 个视频组的平均 NLL 均低于三个基线。折内样本距离最低的方法依次是 Gaussian、Gaussian、FM、RealNVP、FM。RealNVP 的第一折内有一个 160 帧组的平均 NLL 为 17.1111，汇总保留该组。各折共享部分训练数据，折外汇总用于同一数据集的分组稳健性分析。网格证据沿用原始正式运行。

[分折清单](output/group-cv-20261203-v1/cv_plan.json)和[折外汇总](output/group-cv-20261203-v1/cv_summary.json)保存每折和每组结果。原始分折运行及 25 份 FM 权重在 `sg:/data/shangguanrz/pic-edit-experiments/flow-matching-exp06-group-cv-20261203-hCKwW4`，本地证据附有 SHA256SUMS。

## 复现与使用

在大作业目录执行不依赖授权几何模型的单元测试。

```powershell
python -B -m unittest discover -s 'experiments/exp06-smplx-pose/tests' -v
```

服务器已有数据和运行环境。从包含大作业源码的工作目录执行以下 Bash 命令。第一次复现时指定一个新的输出位置和运行名。

```bash
PY=/home/shangguanrz/miniconda3/envs/deepgen/bin/python
SMPLX=/home/shangguanrz/project/pic-edit/add/tools/SMPLest-X/human_models/human_model_files/smplx/SMPLX_NEUTRAL.npz
DATA=/data/shangguanrz/pic-edit-experiments/flow-matching-exp06-vvyVvH/data/tiktok-smplx-v1
GPU=0
CUDA_VISIBLE_DEVICES=$GPU "$PY" experiments/exp06-smplx-pose/scripts/run_exp06.py \
  --device cuda --data "$DATA/poses.npz" --smplx-model "$SMPLX" --run-name exp06-repro-01
```

加 `--quick` 可用一个种子和 4 次更新走完整的读取、训练、似然、采样、网格路径。正式复跑直接使用上述冻结归档。重建姿态库需完整的 TikTok v3 清单和逐序列拟合缓存，执行 `scripts/pose_data.py --dataset-root <已挂载的 TikTokDataset 根目录> --output <新目录>`。旧原始数据路径 `/data/shangguanrz/pic-edit-datasets-test/TikTokDataset` 当前无法在 `sg` 上访问。每个生成归档的键为 `flow_matching`、`realnvp`、`gmm`、`gaussian`，数组每行是 63 个轴角分量，单位为弧度。

用同一 `PY`、`DATA` 变量复现五折实验时，执行以下命令。选择尚未使用的 `RUN` 路径。

```bash
RUN=/data/shangguanrz/pic-edit-experiments/exp06-group-cv-repro-01
CV=experiments/exp06-smplx-pose/scripts/run_group_cv.py
CUDA_VISIBLE_DEVICES=$GPU "$PY" "$CV" run --device cuda --data "$DATA/poses.npz" --output "$RUN/folds"
"$PY" "$CV" aggregate --runs "$RUN/folds" --output "$RUN/evidence"
```

沿用 `PY`、`DATA` 和 `SMPLX`，可在 CPU 上复画报告里的三联图。每次指定一个新输出目录。

```bash
RUNS=/home/shangguanrz/project/pic-edit/workflow/runs/tiktok
CASE=tt_00303_0180_0098
"$PY" experiments/exp06-smplx-pose/scripts/render_fit_example.py \
  --run "$RUNS/$CASE" --pair "$RUNS/pairs/$CASE" \
  --smplx-model "$SMPLX" --pose-archive "$DATA/poses.npz" \
  --output /data/shangguanrz/pic-edit-experiments/exp06-fit-example-repro-01
```

## 文件与上游

- `scripts/pose_data.py` 核验组互斥、帧索引和姿态数组并输出可校验的数据清单。
- `scripts/run_exp06.py` 训练、采样、估计似然及归档。几何与数值评估实现在 `pose_eval.py`，可视化实现在 `pose_mesh.py` 和 `pose_plots.py`。
- [数据清单](output/main-20261201-v1/data_manifest.json)包含帧映射及选中姿态行的指纹。正式姿态归档 SHA256 为 `776458139a07e648b5173da2218a5a66c9bd62afb691d7dacbb83d6817d9b009`，中性几何模型为 `376021446ddc86e99acacd795182bbef903e61d33b76b9d8b359c2b0865bd992`。
- 正式运行归档在 `sg:/data/shangguanrz/pic-edit-experiments/flow-matching-exp06-vvyVvH`。其中 `source-v1.zip` 的 SHA256 为 `ac3d28b2ccf7d01ad23d6f3cbc2110cb5db635d7bc704805bf45febc4dd5e301`。运行目录 `experiments/exp06-smplx-pose/output/main-20261201-v1/` 保留五份 `checkpoints/fm-seed-*.pt` 和五份 `generated-*.npz`。检查点 SHA256 和运行环境写在正式 JSON 里。

数据源见 [Jafarian 与 Park 的 TikTok 数据集论文](https://openaccess.thecvf.com/content/CVPR2021/papers/Jafarian_Learning_High_Fidelity_Depths_of_Dressed_Humans_by_Watching_Social_CVPR_2021_paper.pdf)。估计器和网格参数化见 [SMPLest-X](https://github.com/MotrixLab/SMPLest-X) 和 [SMPL-X](https://smpl-x.is.tue.mpg.de/)。
