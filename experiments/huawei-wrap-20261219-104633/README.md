# 华为模板库 14 张双人三维拟合

**消除相交和还原动作要分开判断。** 固定看最后一轮 T，14 张都没有检测到两人之间的网格相交，检查范围内也未发现前臂自交。5 张的身体和手部投影误差同时降低。h01 挽臂、h06 伸臂、h07 托脸和 h11 靠头仍建议人工复核，暂不整批替换原有几何。

[握手、搭肩与伸臂](report/overview.jpg) · [困难样本](report/review.jpg) · [01–05](report/group1.jpg) · [06–10](report/group2.jpg) · [11–14](report/group3.jpg)

| 14 张汇总 | A 二维基线 | T 三维精修 |
|---|---:|---:|
| 未检出跨人相交 | 5 | 14 |
| 跨人相交三角面对数 | 3852 | 0 |
| 对方网格内部顶点数 | 5347 | 0 |
| 逐图最深穿透均值 mm | 37.84 | 0 |
| 身体误差均值 / 中位数 px | 14.87 / 16.22 | 22.65 / 15.25 |
| 手部误差均值 / 中位数 px | 9.25 / 9.11 | 28.76 / 8.51 |

- h04 两只右手握手，相交从 93 对减到 0，手间最近顶点距离 4.13 mm。h05 搭肩从 435 对减到 0，右手与对方右肩间距 4.76 mm。两张的身体误差均有上升，手部误差降低。
- h06 右侧人物的手从左侧人物肩后露出。原 SDPose 右腕目标换算到 480 × 640 约在 (182,456)，落在男生胸前交叉的手上。按原图改用约 (60,256) 的位置引导拟合，仍用原检测点评分，导致该图手部误差 206.12 px。两人手势和指节仍需独立标注才能判断。
- h01 身体误差从 18.66 升至 62.46 px，h11 从 20.10 升至 50.56 px。h07 托脸手部误差从 9.11 升到 38.94 px。h14 抬腿保住大体轮廓，但手部误差从 7.71 升到 19.42 px。不能凭零相交认定握持、接触和手势都正确。
- h02 是借透视构图，保留远近关系。h09、h12 两人比心的间距目标取 65 mm，属于单图推断。h02、h03、h09、h10、h12 的两类平均误差同时下降。

## 样本和复核方法

SG 原始目录为 `/data/shangguanrz/datasets/华为给的数据/261113_v7_1012模板库`，共 14 张。按路径排序编为 h01 至 h14。[编号图](output/samples.jpg) 和 [索引](output/index.json) 通过原文件及规范化 PNG 的 SHA256 关联，不公开原文件名。SG 实验目录为 `/data/shangguanrz/pic-edit-experiments/4.two-man/huawei-wrap-20261219-104633`，原始数据未改写。

Multi-HMR 672 先定位双人，PromptHMR 和 SAM2 估计身体，再按人物框配对融合手部。SDPose-Wholebody + YOLO11x 在 10 张中检出两人。h05、h06 排除覆盖两人的大框，h10、h14 排除背景小框。用 18 个身体槽位的中位投影距离做两人匹配。评测固定 geometry 134 槽位中置信度至少 0.30、有限且在画面内的目标点。身体为前 24 槽，双手为末 42 槽。误差按图像宽度折成 1080 px，先在单张图内取有效点均值，再对 14 张等权平均。各图误差可能受遮挡和关节归属错误影响。

A 为融合网格再做 100 步二维拟合。G 从 A 增加 154 步空间约束，D 从 A 改变初始纵深并优化 233 步。P 和 H 分别在 D 的基础上追加 171 和 290 步，个别照片从 A 重置对应参数。H 手动标注 h01、h06、h07 的可见腕点、手掌和推测肘位，拟合时降低错配点影响，评分仍保留原点位。S 从每图一个候选再做 181 步，加入前臂与躯干、左右前臂间的表面排斥。T 从 S 继续 132 步，增加表面排斥距离。各轮可调节两人的姿态和平移，相机、体型和根旋转保持不变。不同组的步数、初始位置和损失均有变化，无法单独估计 Codex 的贡献。

每次导出从参数重建后复算指标。Warp 1.9.1 双向查询最近三角面，按 (u, v, 1−u−v) 重算距离。另用三角形边与对方三角面的双向穿越测试统计相交面片对数。前臂自交按主蒙皮关节划分，检查前臂及手与自身躯干、头部，以及左右前臂及手之间的交叉。未覆盖共面重叠、手指内部、全部肢体自交和衣物。图中的间距是指定部位之间最近顶点距离，不是三维真值。侧面和背面来自同一网格，画外肢体和遮挡部分没有独立观测。

## 使用

[逐图指标](report/results.csv) 的 pick 列为选取的候选，path 为相对实验目录的 NPZ 路径。A、G、D、P、H、S、T 分别对应上述方法，F 为逐图选择。每个 NPZ 含网格、相机、体型、根旋转、平移、姿态、目标点和有效点。SG 的 result02 到 result07 分别对应 G、D、P、H、S、T。文件名中的 G 表示该目录的优化后结果，A 表示基线。Normal、Depth、Mask 按 480 × 640 渲染，Depth 是毫米，0 为背景，Mask 的 1、2 为两人。

[模型校验值](output/models.sha) 和 [上游代码校验值](output/source.sha) 记录本次依赖。SG 代码版本 205f756a。复查用下列命令，先在 SG 实验根目录执行，使用新目录名，保留现有输出。

```bash
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/home/shangguanrz/project/pic-edit:/data/shangguanrz/models/SDpose/SDPose-OOD:/data/shangguanrz/pic-edit-experiments/4.two-man/xhs-hug-20261219-012947/warp_env
py=/data/shangguanrz/pic-edit-experiments/姿态估计/four-skeleton-compair/.venv/bin/python
dir="review-$(date +%Y%m%d-%H%M%S)"
"$py" scripts/verify.py "$dir" fit06 && "$py" scripts/selfcheck.py "$dir"
```

要重做初始化，在新实验根目录复制 scripts 后运行 `bash scripts/pipeline.sh pose` 和 `bash scripts/pipeline.sh mesh`。使用 `fusion.py` 生成 baseline01，再按顺序用 refine、depth、polish、anchors、surface、finish 六个 Python 脚本生成 fit01 至 fit06。后续脚本绑定了本轮部分父文件的 SHA，若重算产生不同哈希，须先核对输入与参数并在新实验中重新绑定。未做第二次端到端复跑。

本地实验目录运行 `python scripts/summary.py 新图板目录 TTTTTTTTTTTTTT` 可从缓存重画全套对照，需要 Pillow、NumPy 和微软雅黑。网格及原图保存在实验目录，未加入 Git。本轮没有训练、生成 Qwen 图像或调用外部视觉模型。
