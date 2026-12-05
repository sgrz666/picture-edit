# EXP-02 至 EXP-05 · 复杂分布、高维与误差实验

在 EXP-01 验证 ODE 与密度计算后，比较 Flow Matching、KDE、GMM 和 RealNVP 的分布估计结果。目标包括二维六峰高斯混合、带噪双月、带噪双螺旋，以及由非线性二维块组成的 8 至 128 维乘积分布。各目标都有可复算的密度，能在相同测试样本上计算前向 KL 的蒙特卡洛估计。

| 文件 | 用途 |
| --- | --- |
| `scripts/run_study.py` | 建立独立数据流、拟合模型、计算采样与密度指标并导出运行结果 |
| `scripts/targets.py` | 定义分布参数、真值采样和真值对数密度 |
| `scripts/baselines.py` | 实现 KDE、EM-GMM 和 RealNVP，统一返回原坐标下的样本和密度 |
| `scripts/likelihood.py` | 计算高维密度评估所需的固定探针散度估计 |
| `scripts/metrics.py` | 计算 Sliced Wasserstein-1、KL、NLL 和统计矩误差 |
| `output/main-20261201-v1/` | 正式运行的逐种子 JSONL、聚合 JSON 和图表 |

从大作业目录运行以下命令。

```powershell
python -m unittest discover -s 'experiments/complex-distributions/tests' -v
python 'experiments/complex-distributions/scripts/run_study.py' --quick --threads 1 --run-name complex-check-01
python 'experiments/complex-distributions/scripts/run_study.py' --device cuda --threads 4 --run-name complex-full-01
```

CPU 可省去 `--device cuda`。`--quick` 使用一个种子、较小的数据集和四次参数更新来检查完整数据流。正式运行固定五个种子、1,200 次神经网络参数更新和 batch size 256。每组的 512 个验证点支持基线选择，另 512 个测试点用于密度指标，2,048 个独立真值样本用于生成分布指标。样本量对照复用 EXP-02 对应种子的验证集、测试集、初始潜变量及真值参考，并用同一目标样本池的前缀构成训练集。

正式采样用 RK4 16 步，似然固定用反向 RK4 32 步。维数不超过 8 时计算精确 Jacobian trace，其余以两个沿轨迹固定的 Rademacher 探针近似。`trials.jsonl` 每行含一组训练、评估数据与模型的 SHA256、归一化参数、基线选择结果以及时间。`summary.json` 给出各项均值、跨种子样本标准差和近似 95% Student $t$ 区间半宽。

正式 60 组 FM 运行中，维数从 8 增至 128 时，固定预算下的 KL/维从 0.0214 升到 0.2455 nat/维。六峰 GMM 的 FM KL/维为 0.4583，拟合 GMM 的估计为 0.0018。相同 128 NFE 下，固定 FM 场的 Euler 与 RK4 终点 RMSE 分别为 $1.05\times10^{-2}$ 与 $6.83\times10^{-7}$。详见[研究报告](../../report/研究报告.md)、[逐组记录](output/main-20261201-v1/trials.jsonl)与[聚合数据](output/main-20261201-v1/summary.json)。

正式运行使用远端 RTX 6000D、Python 3.12.14、PyTorch 2.8.0+cu128。冻结的运行源码归档为 `sg:/data/shangguanrz/pic-edit-experiments/flow-matching-coursework-20261201-prDgyw/source-v1.zip`，SHA256 为 `99c5b1d17bfeba15c7ee90e4ab7e0077f853e53d2314ec8ba54de2cb139603f3`。记录中的模型 SHA256 用于标识一次拟合，模型权重在运行结束后释放。

估计器依赖和分布定义见[实验协议](../../docs/实验协议.md)。ODE、反向似然和 Flow Matching 训练入口复用 [EXP-01](../exp01-gaussian/README.md)。
