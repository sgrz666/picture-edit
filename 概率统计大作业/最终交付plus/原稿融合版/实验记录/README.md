# 实验记录与数据来源

## 本次运行

本次使用 Windows CPU 和 PyTorch 2.12.0，对照主种子为 101、211、307、401、503。dual/config.json 中的 2,400 步与 RK4 16 步只对应双人参数量实验。其余脚本的步数不同。各训练 JSON 保留每 100 步的批次平均损失。每个新模型均从随机初始化开始。

|报告位置|记录|复核要点|
|---|---|---|
|表 4-A|controls/rho_*.json|五档相关系数各五次训练，宽 64，1,000 步，时间取标准正态累积分布值，服从均匀分布|
|图 5-A|examples/*.npz|三组 101 号种子独立复跑，目标与生成各 2,048 点|
|表 6-A|controls/hidden.json|每次 10,000 点，字段顺序为均值、方差、相关系数、平方协方差|
|表 6-B|controls/high_*.json、shared/shared_*.json|每个种子按原设置、延长、加宽顺序记录全连接结果。共享块单列。所有方法共用 512 个测试点|
|摘要、图 8-A|mesh/poses_plot.npz|paired 为三组原配对，cycle 为右侧循环移位，generated 为联合模型，single 为六个独立噪声的生成结果|
|表 13 复核|cross/scores.npz|FM、GMM、RealNVP 按种子和帧排列，高斯为确定值。复核 FM 2.96137938，RealNVP 143.89169|
|第 9.4、9.5 节|controls/permutation.json|保留 101 个行号、9,999 次零假设统计量及区间。permutation 是额外一次边缘不变自检。摘要的三人轮换单独构造|
|表 9-A|dual/dual_*.json|同一组测试数据上每种方案五次训练，by_group 顺序为测试笔记 ID 升序。gen_*.npy 保存种子 101 的 751 条生成向量|
|汇总|figures/statistics.json|指标二元数组为均值、样本标准差。配对差三元数组为均值、95% t 区间下限和上限|
|程序测试|test-*.txt、smoke.txt|7＋14＋18 项原测试，以及双人六模型两种子三步快速检查。快速值未用于正文|

## 原记录与边界

EXP-01 至 EXP-06 的原输出位于代码/experiments 各实验的 output/main-20261201-v1。五折汇总在 exp06-smplx-pose/output/group-cv-20261203-v1/cv_summary.json。分组不交叉，不能据此保证不同账号中绝无相同人物。原实验的环境、随机流和试验预算以各自 JSON 为准。合成主实验生成用 16 步，密度用 32 步，比较不同网络时保持样本流相同。

代码/extension/exp07_results.json 是服务器原始六模型记录。历史字段 estimated_mi 表示测试对数似然差，不用于报告的高斯理论互信息。xhs_single_cross_domain.json 为原跨平台记录，本次新结果在 cross 子目录。未对表 14 重跑全预算六模型，原表与新参数量实验分开报告。表 9-A 对照使用共用潜变量，表 14 的联合和独立模型使用不同潜变量。所有补充对照均为对原测试集的探索性分析。

## 冻结输入

- TikTok 训练档案来自 sg 的 /data/shangguanrz/pic-edit-experiments/flow-matching-exp06-vvyVvH/，权重位于 experiments/exp06-smplx-pose/output/main-20261201-v1/checkpoints/。五个 63 维 FM 均为随机初始化后 2,400 步的正式模型。完整指纹在代码/extension/frozen/SHA256SUMS，另与原 results.json 逐一核对。
- 小红书向量和原汇总来自 sg 的 /data/shangguanrz/pic-edit-experiments/flow-matching-exp06-exp07-20261215/ 及其 exp07-dual-126d/。单人沿用 sdpose_opt，双人沿用 sdpose_opt_pen 的既有 SMPL-X 拟合。小红书双人按组大小降序，同大小用种子 20261215 打破平局，贪心装入 10 个桶，前两桶分别测试和验证。代码/extension 中两个 NPZ 保持源端字节。历史预处理脚本以只读文本归档，内有服务器专用路径，复算请使用代码/README.md 的本地入口。
- 网格来自既有 SMPL-X 中性模型，指纹见 render_mesh.py。只固定体型、手部和全局姿态进行 CPU 解码，未运行新的骨架估计。未随包分发模型及平台原照片。

## 原稿融合版新增核对

图 7 的工作流投影参数见 fit_example_manifest.json。图 10、11 保留原 DOCX 内的图像。其 SHA256 与服务器 exp06_xhs_single_fits.png 及 exp07_xhs_dual_fits.png 完全相同。基于原图第一列和六选图第一列的 SIFT 局部描述子匹配，单人三行最强对应候选 0、1、4（689、463、304 个匹配），双人对应 0、2、5（215、225、267 个匹配）。候选索引从零开始，匹配距离比阈值为 0.65。随包仅保留所选帧元数据，不含未选照片。将候选帧号回查 NPZ 后复核六个向量模长，容差 1e-9。此步骤并非重新估计骨架，也不代表真实关节角标注。

single_rows.json 和 dual_rows.json 记录图例顺序。fit_audit.json 列出原始索引、角度、单人得分以及图 9-D 的四组比较。局部旋转取自 SMPL-X 去根后的 21 个关节，髋、膝、肩、肘左右索引依次为 0/1、3/4、15/16、17/18。图 9-D 的所有组合包括原配对本身。真实 101 组的精确换位期望与原配对相差 19.9065，蒙特卡洛均值与观测值相差 19.9090，二者相近。
