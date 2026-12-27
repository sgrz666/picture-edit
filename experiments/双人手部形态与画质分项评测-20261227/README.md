# 双人生成图的手部形态与画质

**在这批 V3 双人图上，不建议用 HandCraft 或 VBench 自动筛除坏手。** 22 个指缝异常中，HandCraft 整图和 VBench 原裁各找出 2 个，4 个明显融合都漏掉了。即使把 HandCraft 的阈值降到 0.01，原裁图也没找到更多阳性。结果只适用于这套生成图与指缝盲标。

[打开离线复核页](report/双人手部质量复核.html) · [带原图与数据的 ZIP](report/双人手部质量复核.zip) · [逐手 CSV](output/hand_scores.csv) · [阈值扫描](output/threshold_metrics.csv) · [结构化统计](output/evaluation_summary.json)

HTML 与同级 `assets/` 一起使用。Windows 本地目录和服务器实验目录都保留完整产物。Git 只收录复现代码、评测约定、模型清单和汇总。页面顶部四个按钮可以跳到典型案例。点表格行切换评测方法，按漏报、误报或不可判告警筛选。点击图片可以放大，左右方向键翻图。导出 CSV 会应用当前筛选和阈值。

[飞书逐手对照](https://bnu-3dv-lab.feishu.cn/wiki/IUspwjDsdimkPAkebtRcj6ndn1d)包含 12 个放大案例、1 张指尖框示例、10 张分任务图版和 2 份 CSV。只在前 40 张图对照历史 Gemini C1，后 40 张标为无记录。附录中每列对应一个候选，每行对应一个手位。点击图版放大查看。

在有完整本地产物、Playwright 和 Chromium 的 Windows 环境中，运行 `python -X utf8 -B scripts/feishu_report.py 新目录名` 可在 `report/` 下重建图文和附件。脚本只读冻结的实验数据，不调用模型或上传飞书。报告中的案例说明和统计结论对应本次固定快照，换数据时需重新核对。发布前先核对目标文档及版本，按仓库飞书指南预检资源。

## 数据和比较方法

从[节点一预检](../HandCraft双人生成图与单手裁图畸形检测对照-20261226/README.md)复用 80 张生成图和 320 个手位，按图像、裁片和原像素哈希核对[历史 V3](../双人纯视觉质量评分与指缝奖励V3离线实验-20261224/README.md)。只对生成图做检测。源图、GT、历史目标骨架仅供报告对照。任务 008、009 在原清单中缺少 GT 路径，页面保留空位。没有生成新图、重估骨架、训练或修手。

V3 把 18 个窄缝粘连和 4 个明显融合标为异常。阴性含自然分离 108 个和正常并指 64 个。另有 126 个无法判断指缝。一个手位只能计一次，保留原来的人物和左右编号。历史框有时会覆盖同一只物理手，不能把 320 个手位当作独立的 320 只手。80 张图中 18 张至少有一处指缝异常，8 张四个手位均可判且正常，其余 54 张至少有一个手位不可判。

每张图送 HandCraft 一次，再给四个手位分别送原始裁片与中心扩大至 1.5 倍、按画布截边的裁片。按作者演示直接传 RGB 数组，再独立测试 BGR 传法。Ultralytics 在数组入口反转通道。每种传法均为 720 个输入。只保留 NMS 后置信度大于 0.01 的框，不调用演示的过滤合并或修复逻辑。

按照[冻结规则](data/protocol.json)，检测中心必须处于原手框且 IoU 至少 0.10。重叠最高的两个候选差不到 0.05 时保留为存疑。高置信度框优先，同手重复框、与已收框 IoU 至少 0.65 的框不另配邻手。裁片内其他手的框不记给目标。原框是包含上下文的裁片，IoU ≥ 0.5 仅供诊断。去掉所有与其他手框相交的手位，整图仍只命中 2/11，两种裁图均为 0/11。在阳性裁片里直接搜索任何超过 0.25 的异常框，两个通道、两种裁法都为零。

## 结果

默认阈值下，召回分母 22，指缝正常告警分母 172。缺框的阳性计漏报。缺框的阴性保留在分母，不计为检出正常。不可判单列。VBench 输入已有裁片，全量出分不代表定位成功。

| 方法 | 异常命中 | 正常告警 | 正常并指告警 | 不可判告警 | 有框或有分 | 仅在检出阴性上告警 |
|---|---:|---:|---:|---:|---:|---:|
| HandCraft 整图 | 2/22 | 10/172 | 5/64 | 3/126 | 76/320 | 10/56 |
| HandCraft 原裁 | 0/22 | 1/172 | 0/64 | 1/126 | 70/320 | 1/54 |
| HandCraft 扩框 | 0/22 | 1/172 | 0/64 | 0/126 | 83/320 | 1/63 |
| VBench 原裁 | 2/22 | 38/172 | 8/64 | 8/126 | 320/320 | 38/172 |
| VBench 扩框 | 1/22 | 41/172 | 9/64 | 4/126 | 320/320 | 41/172 |

整图匹配到 15 个异常框，其中 2 个命中指缝问题，10 个指缝正常，3 个不可判。另有 6 个异常框归属存疑、3 个重复。精确率只在可判告警中算，为 2/12。整图漏掉的 20 个阳性里，17 个缺框，3 个判正常。BGR 对照将整图匹配数从 76 提至 111，命中仍为 2，正常告警从 10 增至 16。扩框对照匹配 192 个，仍未命中阳性。

[先导阈值](data/pilot_thresholds.json)只用任务 002、007 的 16 张图选择。以正常告警率不超过 5% 为约束，先最大化召回，再减少误报，最后靠近默认值。64 张留出图里，HandCraft 整图阈值从 0.25 提到 0.60 后，正常告警从 9/130 降为 5/130，命中仍是 1/14。VBench 原裁从 0.3232 提到 0.60 后，正常告警从 20/130 降为 0/130，两个阈值都未命中。再排除历史重叠任务 009，剩余 56 图的 HandCraft 整图在 0.60 下命中 1/9，正常告警 3/111。任务 006 的 C03 曾用于节点一冒烟，留出仅指未用于阈值选择。

汇总 JSON 含每任务计数、按手位算的 Wilson 95% 区间、ROC AUC、平均精确率 AP 和 5%、10%、20% 正常告警预算下的探索上限。未给出异常框的手位以零分并列，仅用于排序。阈值扫描不能代替留出评估。22 个阳性只分布在 6 个任务，手位区间不反映同一任务内的相关性。

把两个默认告警合起来也很难用于筛图。[组合回放](output/combination.json)显示，全量按 HandCraft 整图或 VBench 原裁任一告警，命中 3/22，指缝正常告警 44/172。两者都报警才拦截时，命中 1/22，正常告警 4/172。64 张留出图中，取并集只多了 17 个正常告警，未多检出阳性。

## 用图检查误差

[手部专用视觉语言模型与漏检复盘](../../docs/生成手缺陷的专用视觉语言模型与漏检复盘_20261227.md)补充了同一手位的 107 对候选排序，以及 SDG 把花瓣粘连算成指缝问题的实例。运行 `python -X utf8 -B scripts/audit_finger_ranking.py` 从锁定的本地逐手表和图版索引复算排序。运行 `python -X utf8 -B scripts/audit_vlm_replay.py` 只读连接 sg，核对三组历史 VLM 预测的初筛、指缝规则和探索性文本过滤。两项检查都不调用模型。

- 任务 007 的 C04，P1 右手。整图报异常 0.786，扩大裁图报正常 0.834。指尖模型的多个框落在花朵上。
- 任务 002 的 C01，P1 两个历史手位均标为融合，手框交叠。整图的低分异常框指向旁边的另一只手，不能算命中。
- 任务 002 的 C02，P2 左手。历史 V2 记为缺指，V3 记为指缝自然。指缝正常不保证其他部位正常。

[历史 C1](../../docs/生成手部质量与畸形评测调研_20261226.md)能按整图和裁片 SHA 对上的有 40 张图、160 个手位。融合字段命中 8/10，正常告警 8/91，8 个参考可判手位未回答。两种模型的默认主通道在此子集均未命中 10 个指缝异常。对照 V2 的 7 个严重异常手位，HandCraft 三种输入和 VBench 两种裁图在默认主通道均命中 0/7。旧 C1 严重规则命中 6/7，另有 18 次告警。旧流程还有编辑要求等上下文，未向外部服务发送任何新图片。

CountHallu 仅对原裁图运行。52 张非方形图先用 ImageNet 均色补为正方形供 MaxViT 判断，YOLO 仍读原片。可计数分达到 0.5 的有 65/320，只有 5 个裁片恰好检出五个指尖。放行的 65 个中有 19 个指缝不可判。计数与指缝是不同问题，V3 没有完整五指可见真值，不能据此计算多指缺指准确率。

DeQA-Score-Mix3 在 320 个原裁上的平均分为 2.194/5。148 个手位有历史 C1 纹理分，Spearman 相关为 0.419。同任务、同手位、C1 纹理分不同的 273 对候选中，DeQA 同向 161 对、反向 111 对、自身并列 1 对，一致率 59.0%。这是两个模型的一致程度，没有独立人评画质标签。DeQA 默认 SDPA 路径报缺失掩码函数，改用 eager 后两批均完整加载且没有缺失键。

## 复现

服务器实验根目录为 `/data/shangguanrz/pic-edit-experiments/RL/双人手部形态与画质分项评测-20261227`。在同一实验族下用新目录复算，保留上游节点一清单和 V2、V3 原目录。复制本目录的 scripts、tests、data 下三个 JSON 配置和 runtime.json，建立空 output、report 和 logs。结果文件均按新建写入。

[环境和代码来源](data/runtime.json)记录 CPU 环境、CUDA 设备、VBench 的官方 Python 文件和哈希。[模型锁](data/models.lock.json)固定 VBench、CountHallu、DeQA 的 Hugging Face 提交和文件摘要。HandCraft 复用节点一 SHA。VBench 以视频帧 BGR 通道为主，RGB 作为对照，模型从第 0 类读取异常分。CountHallu checkpoint 内部记录为 yolov12x.yaml，按发布代码用 640、置信度 0.25、IoU 0.10。所有模型冻结。

```bash
set -e
py=~/miniconda3/envs/deepgen/bin/python
hp=/data/shangguanrz/pic-edit-models/手脸异常评测/HandCraft/2d8a52f1745632336be363ec39d4b1f823a7a7ae/venv/bin/python
export CUDA_VISIBLE_DEVICES=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
# 首次准备模型。已有文件按锁校验。
$py scripts/assets.py --host https://hf-mirror.com
curl -fL "$($py -c 'import json; print(json.load(open("data/runtime.json"))["vbench"]["code"])')" -o data/vision_transformer.py
$py -m pip install --no-deps --target runtime/deqa transformers==4.36.2 tokenizers==0.15.2 icecream==2.1.4
$hp scripts/inputs.py
$hp scripts/review_assets.py
$py -m zipfile -e report/assets.zip report
for stage in pilot rest; do
    n=2
    if [ "$stage" = rest ]; then n=4; fi
    for k in $(seq 0 $((n-1))); do
        $hp scripts/handcraft.py "$stage" --offset "$k" --stride "$n"
    done
    $py scripts/crops.py vb "$stage"
    $py scripts/crops.py count "$stage"
    $py scripts/crops.py deqa "$stage" --batch 8
    if [ "$stage" = pilot ]; then $py scripts/evaluate.py pilot --extra count; fi
done
$py scripts/evaluate.py all --extra count deqa
$py scripts/metrics.py
$py scripts/extras.py
$py scripts/combine.py
$py scripts/verify_release.py
$py scripts/build_board.py 双人手部质量复核 --bundle
$py -B -m unittest discover -s tests
```

本地装有 Playwright 和 Chromium 时可用 `python -B scripts/check_board.py` 验收离线页。原始预测在服务器 output 下的 JSONL 文件。只复核本轮时直接查看现有报告和摘要，无需重新推理。
