# 基于 Flow Matching 的高维复杂概率分布估计及误差分析

*High-Dimensional Complex Probability Distribution Estimation and Error Analysis via Flow Matching*

从有限的目标样本出发，用 Flow Matching 把标准高斯变换为目标分布。作业用可检验的概率密度和统计量研究分布搬运的原理、估计精度的度量，以及目标复杂度、数据量和维度对估计误差的影响。

## 课件与研究路线

课程课件《概率统计与随机过程》第 9 章的选题说明要求体现随机机制、检验生成方法的通用性，并从简单分布开始验证计算正确性（PDF 第 2 页，幻灯片编号 3）。第 9.1 节给出密度的变量代换，第 9.2 节用散度积分表达连续流密度，第 9.3 节用随机时刻的速度回归训练向量场。本文用回归目标训练，用逆向 ODE 估计测试样本的密度，再用已知分布做独立核验。来源见课件 PDF 第 11、28、33、39 页（幻灯片编号 12、30、36、43）。

- [数学推导](docs/数学推导.md)从条件期望的平方损失投影出发，连接概率路径、连续性方程和密度计算。
- [实验协议](docs/实验协议.md)给出分布构造、共用的数据划分、指标和随机种子设计。
- [EXP-01 高斯验证](experiments/exp01-gaussian/README.md)使用一维及相关二维高斯，依次比较中间分布统计量、解析 ODE 与离散求解、学习速度场与解析速度场。
- [EXP-02 至 EXP-05 实验](experiments/complex-distributions/README.md)给出多峰、曲线、高维、样本量和求解器对照的运行方式与结果入口。
- [EXP-06 SMPL-X 姿态分布](experiments/exp06-smplx-pose/README.md)使用真实视频的 63 维身体姿态参数。原始留出集用于似然、旋转和网格诊断，五折交叉验证覆盖了全部 26 个来源视频组。
- [精修版 Word 作业（含流程图）](report/概率统计大作业_FlowMatching_精修版_含流程图.docx)和[研究报告](report/研究报告.md)包含六组实验的数学推导、结果与复现方法。Word 第 8 节先用中文流程图串起原图、姿态参数、训练、生成和留出评估，再展示一张真实舞蹈帧的拟合。

| 实验 | 研究对象 | 主要检验 |
| --- | --- | --- |
| EXP-01 | 一维高斯与相关二维高斯 | 条件期望速度、解析轨迹、密度换元和学习误差 |
| EXP-02 | 多峰 GMM | 真值密度误差和模态覆盖 |
| EXP-03 | 带噪双月与螺旋 | 非线性结构的样本质量和留出似然 |
| EXP-04 | 8、16、32、64、128 维分布 | 在固定分布族、样本量及预算下的维数效应 |
| EXP-05 | 样本量、积分步数和种子 | 有限数据、数值积分与重复训练的影响 |
| EXP-06 | 真实视频的 63 维 SMPL-X 身体姿态 | 视频组留出似然、旋转分布与网格解码 |

## 本地检查与复现

在 PowerShell 中进入独立作业目录。代码依赖 `torch`、`numpy`、`scipy`、`matplotlib`、`scikit-learn` 和 `threadpoolctl`。

```powershell
Set-Location 'D:\codeplus\pictureedit\概率统计大作业'
python -m unittest discover -s 'experiments/exp01-gaussian/tests' -v
python -m unittest discover -s 'experiments/complex-distributions/tests' -v
python -m unittest discover -s 'experiments/exp06-smplx-pose/tests' -v
python 'experiments/exp01-gaussian/scripts/run_exp01.py' --quick --run-name gauss-check-01
python 'experiments/complex-distributions/scripts/run_study.py' --quick --run-name complex-check-01
```

每次运行使用一个新的 `--run-name`。结果保存在各实验的 `output/<run-name>/`，数值表可从 JSON 读出。命令去掉 `--quick` 后执行正式配置，有 CUDA 的环境可为第二条实验入口加 `--device cuda`。

## 参考资料

- 《概率统计与随机过程》第 9 章《复杂分布估计》，课程提供的课件。
- Lipman 等（ICLR 2023）。[Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747)
- Lipman 等（2024）。[Flow Matching Guide and Code](https://arxiv.org/abs/2412.06264)，[作者的 PyTorch 实现](https://github.com/facebookresearch/flow_matching)。
