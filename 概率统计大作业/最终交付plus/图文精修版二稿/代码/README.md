# 复现实验

命令均从「代码」目录开始。先安装 requirements.txt 中的包。原记录和 CPU 复核环境各自独立，版本见实验记录。以下命令行使用 PowerShell。

~~~powershell
python -m pip install -r requirements.txt
python -B extension/verify.py
python -B -m unittest discover -s experiments/exp01-gaussian/tests -v
python -B -m unittest discover -s experiments/complex-distributions/tests -v
python -B -m unittest discover -s experiments/exp06-smplx-pose/tests -v
~~~

## 原有单人及合成实验

~~~powershell
$tag = Get-Date -Format yyyyMMdd-HHmmss
$pose = 'experiments/exp06-smplx-pose/data/tiktok-smplx-v1/poses.npz'
python -B experiments/exp01-gaussian/scripts/run_exp01.py --quick --threads 1 --run-name "gauss-$tag"
python -B experiments/complex-distributions/scripts/run_study.py --quick --threads 1 --run-name "complex-$tag"
python -B experiments/exp06-smplx-pose/scripts/run_exp06.py --quick --skip-mesh --threads 1 --data $pose --run-name "pose-$tag"
~~~

正式实验移除 --quick，换用新运行名。五折在同一 PowerShell 会话执行下面两行。

~~~powershell
python -B experiments/exp06-smplx-pose/scripts/run_group_cv.py run --data $pose --threads 2 --output "runs/cv-$tag"
python -B experiments/exp06-smplx-pose/scripts/run_group_cv.py aggregate --runs "runs/cv-$tag" --output "runs/summary-$tag"
~~~

## 新实验与双人原协议

切换到 extension。下列命令分别启动，互不覆盖。前四个正式训练脚本和跨平台复核可耗时数分钟到数十分钟，按 CPU 和内存情况调整 ProcessPoolExecutor 的并发数。所有新实验从随机初始化开始，跨平台实验的 FM 只读取 frozen 下五个冻结模型。

~~~powershell
Set-Location extension
$out = "../../复跑-$(Get-Date -Format yyyyMMdd-HHmmss)"
New-Item -ItemType Directory -Path $out
python -B dual_full.py "$out/smoke" --quick
python -B study.py "$out/dual"
python -B controls.py "$out/controls"
python -B shared.py "$out/shared"
python -B examples.py "$out/examples"
python -B cross_domain.py "$out/cross"
python -B dual_full.py "$out/dual_original"
python -B figures.py "$out/figures"
~~~

study.py 的 width=0 表示两个独立的宽 256 网络。controls.py 包括高斯配对、平方协方差、置换与 128 维对照。shared.py 单独训练共享块。examples.py 复跑二维插图。cross_domain.py 给出逐帧分数。dual_full.py 无 --quick 时按表 14 的六模型原协议复训，快速模式仅测通路。figures.py 默认用随包完整记录重画中文图，字体用微软雅黑。若使用本次新跑的结果，改用以下命令，要求输出目录不存在。

~~~powershell
python -B figures.py "$out/redraw" "$out"
~~~

## 可选的人体图

在 extension 中执行 python -B select_mesh.py "$out/mesh"，需要先完成 study 和 controls。若已有授权中性模型，安装 smplx，将 render_mesh.py 和 ../experiments/exp06-smplx-pose/scripts/pose_mesh.py 复制到新 mesh 目录，进入该目录执行 python render_mesh.py 模型绝对路径。脚本会核对版本指纹。若只需查看结果，请直接使用实验记录/mesh 的四张 PNG。其他历史实验目录的说明以原运行环境为准。

## 图例与换位得分复算

从代码目录执行 python -B extension/fit_audit.py 即可核对图 8-B、9-A、9-D 的数据。只需要 NumPy。执行 python -B extension/fit_charts.py 新图目录 可以重绘三张图，需要 Matplotlib 和微软雅黑。原始拟合图见正文图 7、10、11，均来自原报告，未用新模型替换。

## 最后一轮复验

从代码目录切换到 extension。脚本默认在 CPU 上计算。建议在独立环境使用实验记录/versions.txt 中的版本，重训练时需要 PyTorch。本轮实际使用 Python 3.13.13，PyTorch 2.12.0+cpu。五个并发进程可按本机内存调整。

~~~powershell
Set-Location extension
python -B verify_final.py
$run = "../../新复验-$(Get-Date -Format yyyyMMdd-HHmmss)"
python -B replay.py "$run/replay"
python -B diagnostics.py "$run/replay" "$run/diagnostics.json"
python -B final_plots.py "$run/plots"
~~~

replay.py 重训 15 个方案与种子组合。独立方案包含两个子网，因此共训练 20 个网络。每次与原始记录核对跨人误差，种子 101 还核对逐元素结果。单人采样加载五个已校验的训练权重，不再训练。diagnostics.py 使用新采样文件、固定小红书和 TikTok 向量及原表 9-A 各组分数。final_plots.py 按随包的 diagnostics.json、external.json 重画路线和四张统计图，需要微软雅黑。verify_final.py 从随包向量复算整套诊断，再从外部逐帧 NLL 复算人物组和区间。

### 可选的外部数据步骤

已持有同版 Hi4D_pilot_v1 子集时，运行 python -B hi4d_extract.py 数据集目录 新文件.npz。脚本读取既有 SMPL 与相机数据，先核对两份索引指纹。再运行 python -B external.py 新文件.npz 外部结果.json。外部评分从原始训练集按种子重建网络，在每次评分前要求全部参数指纹与随包记录完全相同。不同 CPU 或软件版本可能导致浮点差异而中止。这个限制用于保护外部评估的一致性。无需外部文件也可复算随包的 450 个逐帧分数的汇总和区间。

## 补充图例

在代码目录运行 python -B extension/extra_figures.py 新图目录。需要 NumPy、SciPy、Matplotlib 和微软雅黑。命令以已保存的向量、测试得分和合成实验记录为输入，生成八幅图和 numbers.json，不训练模型。

## 关节分布、双人相关矩阵和数值示例

从代码目录运行 python -B extension/visual_checks.py 新输出目录。路径必须尚未使用，需 NumPy、SciPy、Matplotlib 和微软雅黑。程序用保存的向量及逐次记录计算统计量，生成 11 幅图与 summary.json。无需重新训练。图中按主值旋转的模长计算角度，未新增人体估计结果。

## 一键快速演示

在交付根目录双击 `一键运行演示.bat`，或命令行运行 `python -B 代码/demo_quickstart.py`，约 5 秒内完成全部五个模块的演示并在 `demo_output/` 输出四合一总览图和摘要文本。
