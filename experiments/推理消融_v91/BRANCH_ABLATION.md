# Native V9.1.1 分支推理消融

用同一套冻结权重对比 Global、Hand、Face 的八种组合与原生 Qwen。所有配置共用 20 对留出条件、seed 42、20 步、BF16、同一 scheduler 和 true_cfg_scale=1.0。每对样本沿用自己的目标 Canvas。推理仅使用 Source、姿态条件和锁定 Prompt，评测与对比图才读取目标 RGB。

服务器实验目录为 `/data/shangguanrz/pic-edit-experiments/推理消融/adapter推理消融`，正式产物位于其 `正式第一阶段/` 子目录。冻结配置在正式子目录的 `configs/stage1.json`，样本和原始资产指纹在实验根的 `data/samples.json`，评测器指纹在正式子目录的 `configs/evaluator-lock.json`。20 对由 8 对单人、6 对双人和 6 对双人近手压力样本组成。近手组按目标手部掩码交叠和手部点距选择，接触标签覆盖由评测单列。12 对双人与 update 125 ODE 门禁样本的 pair ID 重合数为 0。

| 结果目录 | Global | Hand | Face |
|---|---:|---:|---:|
| `e-1-原生Qwen` | — | — | — |
| `e0-Adapter全旁路` | 0 | 0 | 0 |
| `e1-完整架构` | 1 | 1 | 1 |
| `e2-global only` | 1 | 0 | 0 |
| `e3-仅Hand` | 0 | 1 | 0 |
| `e4-仅Face` | 0 | 0 | 1 |
| `e5-Hand和Face` | 0 | 1 | 1 |
| `e6-关闭face` | 1 | 1 | 0 |
| `e7-关闭hand` | 1 | 0 | 1 |

## 权重与注入

双人 V9.1.1 direct RL 固定 update 125，路径与 SHA256 见 `configs/stage1.json`。SHA256 为 `b5b048799f441693a1fbff9b030400bd9ed09fef7bc51668348c493da7a42f43`。该权重通过 ODE 门禁，续训入口为 update 115，初始化为 warm start `f27f356d…`。祖先含 Bilibili 20k `d1a655a8…` 和双人 V7 192 `eca8f5ec…` 的新增模块。update 130 有提交记录，同步 ODE 门禁止于 update 125。

Global 同时控制 Body、PoseLink 和 Interaction 的块输出残差。Body 与 Interaction 共享对 Qwen Hidden 的 Query 投影，ConvInput 为 Body 准备几何特征。V9.1.1 本路径的写入由块输出残差，以及共用 Qwen Attention Hook 的 Contact Hand V3 与 FaceID 完成。两者读同一个 pre-RoPE Query，Hand 的状态和 FaceID 的 K/V 各自维护。手分支内的 Native Attention LoRA 增量与 Hand 一起缩放。

正式批次沿用 update 125 验收的 `DualControlOptions.detail=True`，Body 几何继续使用深度细节编码。Legacy Face/Hand/Detail 控制器仍按 V9.1.1 的生产配置关闭。实验根目录下的 `output/` 和 `report/` 保存预检口径的产物。正式 E−1 复用预检时加载 Adapter 之前生成的原生基线，导入时核对请求及图片 SHA。E0 到 E7 使用正式配置生成，诊断不会混入预检结果。

相对 checkpoint 原生强度的倍数在残差写入处生效。Body 和 PoseLink 可再独立乘各自倍数。局部关闭时编码器可以计算候选残差供诊断。E−1 在安装或读取 Adapter 前生成。E−1 和 E0 的逐步速度张量、初始噪声和最终 PNG 都做 SHA 核对。比较失败会终止对应 GPU 分片。

## 查看与复现

在服务器进入 `正式第一阶段/`。

```bash
find output -name request.json -type f | wc -l
find output -name parity.json -type f | wc -l
tail -f logs/gpu1-*.log logs/gpu2-*.log
```

每个 `output/<配置>/<样本>/` 有原图、`request.json`、逐步逐层 `diagnostics.json` 和 `残差空间图.npz`。空间图第一维对应诊断 JSON 的 `sites`，第二维是原始和实际注入 RMS，最后两维对应目标 token 网格。采集点位为 checkpoint 原调度和路由之后、写回类型转换之前。条件未触发的分支没有写入记录。

`report/第一阶段/review/` 按样本横向显示目标 GT、Source A、九组原图与统一目标 ROI 裁剪。原像素裁剪在 `crops/`。评测产物包括 `逐样本.csv`、`分场景汇总.csv`、`配对差值.csv`、逐样本 JSON 和 SDPose 叠图。叠图中白圈是目标关节，彩色点是生成检测。两张卡收齐 180 张并退出后，`scripts/finish_branch_ablation.sh` 会自动开始核对和评测。

`blind/` 用逐样本打乱的 A–I 匿名列。可用 `盲评表.csv` 分别填手部畸形、面部畸形和接触正确性，填 0、1 或留空，接触只评可见且目标可判断的样本。完成评分后用 `盲评答案.csv` 回填配置。SDPose 使用 geometry134 槽位、Body17 映射与 0.30 置信度门。身份由 SCRFD + GlintR100 按人匹配，服饰用 DINOv2，背景只在与 Source A 可对齐且排除动态前景的区域计算掩码 LPIPS。接触代理仅在固定目标有正接触证据时统计。

用 `bash scripts/launch_branch_ablation.sh` 提交两张卡的分片，日志会列出 GPU 和进程号。已完成的配置样本按配置和图片 SHA 校验后复用，部分产物保留供核查。全部 180 个配置样本写入后可用下列命令导出一份独立报告。

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 /home/shangguanrz/nihaochen/envs/qwen21/bin/python scripts/review_branch_ablation.py --name 复核
```

## 第一阶段结果

共核验 180 张生成图、180 份逐样本评测、20 张横向图、20 张匿名横图、846 张手脸裁剪和 180 张姿态叠图。20 对 E0 与 E−1 的初始噪声、20 步速度张量和 PNG 全部一致。下表是同一样本配对差值的分场景均值，符号为左侧配置减右侧配置。

| 场景 | 样本 | E2−E0 Body17 OKS ↑ | E2−E0 背景 LPIPS ↓ | E3−E0 手势 ↑ | E4−E0 已检出人脸 Glint 余弦 ↑ | E5−E1 手势 ↑ |
|---|---:|---:|---:|---:|---:|---:|
| 单人 | 8 | −0.017 | +0.150 | −0.005 | −0.031 | +0.154 |
| 双人 | 6 | −0.011 | +0.085 | +0.003 | −0.034 | +0.093 |
| 双人近手压力样本 | 6 | −0.002 | +0.134（4 对） | −0.011 | −0.041 | +0.068 |

- Global 单开在三个场景均增加背景变化，Body17 OKS 均值略降。普通双人和近手双人的服饰外观分分别提高 0.032 和 0.022。完整架构去掉 Global 后，普通双人服饰外观下降 0.034，同时手势改善 0.093、背景 LPIPS 下降 0.092。精简时可优先验证默认关 Global，同时保留有服饰保真需求的对照。
- Hand 单开与原生基线的手势均值差在 0.011 以内。Hand 和 Face 联合启用相较 Hand 单开，普通双人手势下降 0.038，近手双人下降 0.012，单人提高 0.026。普通双人的中位数差为 −0.004，说明均值下滑集中在部分样本。
- Face 单开在三个场景的已检出人脸余弦均下降。普通双人人脸检出从 11/12 提高到 12/12，其计入漏检的身份分同时提高 0.037。完整架构关闭 Face 后，计入漏检的身份分在三个场景均提高，分别为 0.005、0.020 和 0.026。
- 完整架构 Hand Attention 注入 RMS 与同 ROI Hidden RMS 的比值均值为 2.28–2.47。该观测可用于选择下一轮 Hand 强度对照。Body、PoseLink 的独立收益和残差剂量效应需要各自的配对试验。当前轮固定为一个 checkpoint、一个种子。

12 对双人的正接触标签覆盖为 0，自动评分表保留接触字段为空。手和脸的畸形率、真实接触正确率留给匿名目视复核，Hidden Cosine 本轮未统计。预检与正式批次在 Global 关闭且 Hand 启用的单个检查样本上观察到非逐位一致的输出，两批初始噪声相同。
