# 单样本双人闭环 rollout 与同图评分

用小红书 RL 档双人样本 `xhs_two_rl_vpair_1351_692ecf82` 跑一轮，检查 Qwen3-VL 能否区分 8 张候选，再把 DeepSeek Flash 的评分放到相同的几何门槛下比较。单个样本无法测出泛化效果或判定哪个模型更准确。

## 独立 CLI 复评队列

[scripts/agy_queue.py](scripts/agy_queue.py) 复用本次锁定的 8 张旧画布候选。按仓库根目录设置 `PYTHONPATH`，给脚本传 `--queue <专用数据库路径> submit <原同图复评目录> <新目录> --model hydrogen`。也可选 `neon`。提交只核验本地图片并登记任务。外部复评需另外授权，执行端显式传 `--queue <同一数据库路径> worker --name <名称> --allow-external` 才会调用 agy。每次领取一个组，校验模型、独立会话、18 张输入的读取记录、8 张候选的排序和框，再写入 `attempt-NNN/verified.json`。该队列不接在线训练，不与训练队列共用数据库。

历史 `replay_strict_spatial.py` 显式保持原评分规则。新协议的遮挡处理、人体异常框人工校准、空间奖励和留出集入口见[空间 RL 说明](../../src/pose_control/qwen21_semantic_rl/README.md#空间-rl)。本次代码修改未重跑下列结果。

## 同图逐张评分与 18 图盲评一致性

[compare_hydrogen_modes.py](scripts/compare_hydrogen_modes.py) 只读取存档，不调用 agy。设置 `PYTHONPATH=.` 后，传 `--study <同批8图的Hydrogen逐张judge-test目录> --blind <strict目录下的agy-20261213T134620> --output <新报告.json>`。按源图、姿态图和候选 SHA256 对齐，核对首次独立评分、Rubric、模型及组级回执。手、脸、交互和身体分别统计原始整数分的同分率、平均绝对误差、二次加权 κ、严重程度分歧数和漏评数。

两种评审的提示词、裁剪呈现与会话粒度均有差异，指标描述整套流程的一致性。没有人工真值时不能据此判断谁更准确。原来的逐张 DeepSeek、Qwen 记录和另一批修复候选不能替代同八图的 Hydrogen 记录。

## 原图尺寸回归

[720 × 960 原尺寸结果](output/native-size-20261213T155500/results/groups/xhs_two_rl_vpair_1351_692ecf82/native.png) · [评估记录](output/native-size-20261213T155500/results/eval.json)

从同一视频的两张 720 × 960 帧重新构建条件。默认生成内容为源图尺寸，内部画布为 736 × 960（2760 个目标 token），导出时去除右边 16 列。原实验 1600 个目标 token 的预算只允许 544 × 726 的内容。旧清单、旧评审与旧坐标保留原样，不能混用两个尺寸的骨架、框、掩码和轨迹。

服务器目录 `/data/shangguanrz/pic-edit-experiments/RL/单样本双人闭环rollout/runs/native-size-20261213T155500`，新条件在 `catalog/manifest.json`。使用双人 Spatial RL 第 1 步 LoRA（SHA256 `607fefe85c78c449003be78f06ec941859e1d4177b835954d9ec28fec51fad0d`）、原始提示词、种子 10042、20 步。实机验证最终 PNG 与内部有效区域逐像素一致。检出 2 人，姿态 OKS 0.9925，身份余弦 0.3073，背景奖励 0.6155。手部合理性可测数 0/4，未验证质量提升。没有执行训练。

新建实验在 `build-real-catalog` 时省略 `--max-tokens`，再把新条件目录传给 `single-sample --catalog`。用旧清单会沿用已锁定的画布。独立生成时可以直接将新目录里的 `source.png` 和 `pose.png` 传给 `rollout`，不填写高度和宽度。详见[画布与导出规则](../../src/pose_control/qwen21_semantic_rl/README.md#真实配对样本与单样本闭环)。

## Hydrogen High 提示词与蒙版修复对照

[修复对照页](output/qwen-compare-20261213T110606/round-01/hydrogen-repair-20261213T152510/修复对照.html) · [蒙版范围对照图](output/qwen-compare-20261213T110606/round-01/hydrogen-repair-20261213T152510/蒙版范围对照.svg)

沿用种子 42 的失败图及第一轮 Spatial RL 第 1 步 LoRA（`607fefe85c78c449003be78f06ec941859e1d4177b835954d9ec28fec51fad0d`）。修复模型为 Qwen-Image-2.1。Hydrogen High 先读源图、骨架及失败图，结合上轮诊断，给出一条独立手腕、双手轻触、双腿姿势和背景恢复的英文指令。7 组固定初始噪声、种子 10042、20 步。原始提示词重新生成、增加通用质量提示词、旧版交互提示词重新生成三组输出与历史 PNG 的 SHA256 一致。

小范围手部蒙版沿用之前双手接触区域的 6 个可编辑 token。多区域蒙版使用第一次 Hydrogen 评审的异常腿脚、脸、手及接触框。身体框横纵各扩 40、78 像素，手和交互各扩 45、60 像素，脸各扩 24 像素，裁到画布后合并，共 870/1564 个可编辑 token。这一对照同时改变覆盖范围、区域和掩码权重，不能把改善只归因于面积。原始提示词重新生成也换了失败图的采样种子和步数，因此判断新提示词效果应和同种子对照组比。

| 方法 | 盲评名次 | 报多腿 | 交互 / 4 | 姿态 OKS | 身份余弦 | 背景奖励 |
|---|---:|---|---:|---:|---:|---:|
| 修复前原图 | 7 | 是 | 1 | 0.9031 | 0.2831 | 0.5896 |
| 原始提示词重新生成 | 2 | 否 | 1 | 0.9926 | 0.2148 | 0.5269 |
| 增加通用质量提示词 | 6 | 是 | 1 | 0.9268 | 缺失 | 0.5832 |
| 旧版交互提示词重新生成 | 5 | 是 | 2 | 0.9272 | 缺失 | 0.5478 |
| 针对性修复提示词重新生成 | 1 | 否 | 1 | 0.9898 | 缺失 | 0.5152 |
| 修复提示词＋失败图片 | 3 | 否 | 1 | 0.9832 | 0.1932 | 0.4860 |
| 修复提示词＋失败图片＋小范围手部蒙版 | 8 | 是 | 1 | 0.9032 | 0.3031 | 0.5949 |
| 修复提示词＋失败图片＋多区域蒙版 | 4 | 否 | 1 | 0.9854 | 0.2748 | 0.5819 |

仅多区域蒙版同时消除了明显的侧伸腿，并满足姿态、身份和背景三项独立约束。双手交互仍有融合，未达至少提高 0.75 的要求。旧版交互提示词重新生成提高 1 分，但仍报多腿且身份匹配不完整。手部独立合理性全部不可测。严格离线筛查通过 0/7，未写入训练数据，未更新权重。此次基准交互为 Hydrogen 新会话打出的 1 分，不能同旧 Qwen 的 0 分直接做差。

本地结果在下文 `$round/hydrogen-repair-20261213T152510`。服务器在原工作目录下 `output/round-01/hydrogen-repair-20261213T152510`。查看 `draft/hydrogen/response.json` 的诊断和修复词、`plan.json` 的实验变量、`generation.json` 的逐图轨迹和 `measurements.json` 的 SDPose、glintr100 和源图背景结果。复测时新建同层目录，切勿覆盖已有结果。先在本地仓库根目录设置下文的 `$env:PYTHONPATH` 和 `$exp`。仅在允许发送实验图片至指定评审服务时运行两次 CLI。

1. 本地运行 `python "$exp/scripts/repair_judge.py" $newdir --stage draft`。使用 agy 1.5.30、Hydrogen High。将生成的 `draft/` 及 `scripts/run_repair_group.py` 用 scp 复制到服务器新目录，保留相对层级。
2. 在服务器新目录下使用实验快照的 `src/`，确认 GPU 2 至少有 70 GiB 空闲。执行 `PYTHONPATH=. CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 ~/nihaochen/envs/qwen21/bin/python -Bu scripts/run_repair_group.py`。只复现相同采样时直接复用本次冻结的 `draft/`，不要重新生成指令。
3. 用 scp 将 `images/`、`plan.json`、`generation.json`、`measurements.json` 复制到本地同一新目录。先执行 `python "$exp/scripts/repair_judge.py" $newdir --stage review`，再执行 `python "$exp/scripts/repair_results.py" $newdir`。评审不接收方法名、旧评分、提示词草稿或目标真人图。报告显示中文方法名，随机化顺序仅用于隐藏条件。

## Antigravity CLI 单组盲评

[逐图 BBox 对照](output/qwen-compare-20261213T110606/round-01/strict-20261213T121155/agy-20261213T134620/review.html) · [种子 45 多腿框图](output/qwen-compare-20261213T110606/round-01/strict-20261213T121155/agy-20261213T134620/seed45.svg) · [逐项评分](output/qwen-compare-20261213T110606/round-01/strict-20261213T121155/agy-20261213T134620/summary.json)

使用已生成的 Stage 5 Joint 候选，未训练。Windows 本机 agy 1.5.30，两个独立 `-p` 进程各处理一组 8 张，显式选择 `gemini-4-neon-high` 和 `gemini-4-hydrogen-high`，均传入 `--effort high`，不续接会话。两个请求并行，不能用两者耗时之和作为批次墙钟时间。每个会话均有 18 次成功读图，1 个用户回合，8 份有效候选和完整排序。各自的会话摘要不同。

| 模型 | 腿部命中 / 误报 | 手部严重原分 → 严格分 | 脸部严重原分 → 严格分 | 返回框 | 墙钟秒 | CLI 总 Token |
|---|---|---|---|---:|---:|---:|
| Neon High | 6/6，0/2 | 8 → 18 / 32 | 0 → 1 / 16 | 67/72 | 268.96 | 97491 |
| Hydrogen High | 6/6，0/2 | 8 → 29 / 32 | 1 → 4 / 16 | 68/72 | 154.05 | 81529 |

两边按图检出全部 6 张腿部异常，右侧人物异常腿框的跨模型 IoU 中位数为 0.891。43、44 只作腿部对照，Neon 另报 43 双臂融合。两者前四名均为 44、43、45、46，后四名只交换 47 和 48 的次序。32 只手的严格分仅 17 项同分。空框都出现在右侧人物的右手，Neon 缺 5 个，Hydrogen 缺 4 个。可与 SDPose 比较的手框分别为 26 个和 27 个，IoU 中位数为 0.475 和 0.532。身体异常框只画出局部，不能拿完整人框计算定位准确率。没有独立的手脸真值和人工像素框。

模型看到的编号 C1–C8 按 47、44、49、42、46、43、48、45 映射，工作区只含原图 A、姿态、8 张生成图、8 张对应局部拼图。拼图来自同一套严格版 ROI，按原像素拼接，交互块边缘与相邻的部分小字标签有重叠。每个候选单独返回身体、脸、手、交互和保持评价，沿用严格版枚举和限分，另输出独立组内排序。旧 DeepSeek、Qwen 分阶段分别评图，不能将两轮的差异全部归因于模型。前后两次 `agy usage` 显示 Gemini 五小时剩余额度 91% → 87%，周剩余额度 98% → 96%。这些是账户读数，不能按模型归因或换算成本。

在下文的 `$round` 下进入 `strict-20261213T121155/agy-20261213T134620` 查看本轮文件。服务器同级目录存档。两个模型子目录的 `events.jsonl` 只留事件类型、计时和文件名，`metrics.json` 是会话及用量，`response.json` 是原始结构化回答。根下 `manifest.json` 记录图片哈希、提示词和匿名编号，`schema.json` 是输出约束。验收包括模型 ID、读图覆盖、文件完整性、排序、0–1000 坐标、分数和错误类型。HTML 支持逐项聚焦、SDPose / 送评裁剪叠加，并附 16 张静态 SVG 框图。

在仓库根目录按下文定义 `$env:PYTHONPATH`、`$round`、`$exp`。使用新的输出名。以下第一条 Python 命令默认仅准备并校验输入；如需新一轮外部评分，明确选择 `--run` 并使用另一个新目录，确认 agy 可用和额度。第二条从已有回答生成页面，用在尚未生成页面的运行目录。脚本不会覆盖已有结果。

```powershell
$strict = "$round/strict-20261213T121155"
python "$exp/scripts/agy_group.py" $strict "$strict/agy-check"
python "$exp/scripts/agy_review.py" "$strict/含两份有效回答的新目录"
```

## SpatialFlow-GRPO 同分回放

[检测框与区域优势](output/qwen-compare-20261213T110606/round-01/strict-20261213T121155/spatial-20261213T131139.html) 保留原来的双模型评语。选择种子后可以切换检测、送评裁剪、目标对照和热图。点表格行查看单区证据、坐标及统计。原始人框包含未匹配的检测，例如种子 46 检出 3 框，只有 2 框与目标人物匹配。SDPose-Wholebody + YOLO11x 的匹配框用于定位。旧版 VLM 框只供对照，严格版没有多腿缺陷的精确框。原始评分页在本地另存为 `review-before-spatial.html`。

8 张图的 DeepSeek 严格总分均为 1。同一人同一部位的原始局部分数除以 4，按组标准化，至少 4 个有效观测且标准差大于 0.05。脸手漏检记零并用目标框，不可判记零，双手接触证据缺失则跳过。只将严格局部分 ≤ 1 的正优势归零，保留负优势。身体结构只做筛查。本批 6 个脸手区域各有 8 个奖励值，交互有 6 个。种子 43 的左侧人物左手优势 +1.877，右侧人物两只手漏检，优势 −2.121 和 −1.508。即使局部得正，也不代表整图合格。

按仓内 [SpatialFlow-GRPO 实现](../../src/pose_control/qwen21_semantic_rl/spatial_loss.py) 做单独消融。原训练为 `region_proxy`。本次采用 `spatialflow_paper`，β 0.7、τ 0.01，全局优势和全局、KL 损失系数均为零。概率比为 1 时，把所有局部优势置零，或沿用 500 步预热的第 0 步，策略项对 token 对数概率的梯度均为零。关闭预热并设区域混合系数为 1 后，该梯度范数为 0.050375。热图按 34 × 46 网格展示负梯度方向。掩码重叠处会混合，局部正优势归零不代表重叠 token 的总梯度为零。

用最初采样的 Stage 5 Joint 权重 `fc81eeb1…` 回放 8 × 3 条真实转移，最大概率比偏差为 0，448 个 LoRA 张量梯度非零，总范数 0.002336。未创建优化器，参数摘要未变。该诊断验证梯度通路，未验证更新后的出图质量，也未修改线上奖励或训练默认值。所有区域也同分时应跳过该组的奖励更新，不能靠放大零方差制造优势。

服务器从下文工作目录进入 `output/round-01/strict-20261213T121155/spatial-20261213T131139/`。结果在 `gradient.json` 和 `spatial.json`，测试日志为 `verify.log`（303 项通过）。在 GPU 2 可用且余量至少 70 GiB 时可用以下命令复现，仅输出新的诊断文件。

```bash
PYTHONPATH=. CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 \
  ~/nihaochen/envs/qwen21/bin/python scripts/replay_strict_spatial.py .. gradient-repeat.json
```

从本地仓库根目录重建页面时设置 `PYTHONPATH=.`，将已验证的 `gradient.json` 放在严格复评目录下一个新的子目录，运行 `python "$exp/scripts/spatial_inspector.py" $strict $newdir`。其中 `$strict` 是 `$round/strict-20261213T121155`，`$newdir` 是该子目录的完整路径。生成的 HTML 文件以子目录名命名，保留旧页面和评语。

## 严格复评 dual-anatomy-v2

[新版逐图对照](output/qwen-compare-20261213T110606/round-01/strict-20261213T121155/review.html) 依次显示旧分、新版原分、严格分。点击分数看证据，展开每张图下方的裁剪区看模型输入。每张候选独立检查 4 次，先看全身与全宽下半身，再分别检查两张脸、四只手与双手接触，最后用 A 和姿态图检查保持性。两端相同的 32 组检查包含 112 份图像输入，清单 SHA256 为 `71fd5f850e9c0d5d9cdde9278b1f24c75073f1b2cbdb400e2dddeb8c6c8814eb`。同一张图会在不同检查中重复出现。

| 复评结果 | 本地 Qwen3-VL | DeepSeek Flash |
|---|---:|---:|
| 多腿或多脚检出，按图 | 0/6 | 6/6 |
| 两张对照图的腿部误报 | 0/2 | 0/2 |
| 脸部严重低分，原判 → 限分后 | 0 → 0，16 张可判 | 0 → 4，14 张可判 |
| 手部严重低分，原判 → 限分后 | 0 → 0，32 只可判 | 8 → 22，31 只可判 |
| 交互严重低分，原判 → 限分后 | 0 → 0，8 张可判 | 4 → 6，8 张可判 |

腿部参照来自上一轮的目检名单，模型看不到名单。6 张异常图均被 DeepSeek 标出，但 42 有肢体归属偏差，46 还报告了可疑的额外手臂。Qwen 在 47 报缺臂，未计作腿部命中。更换检查方式后，Qwen 从 32 只手全报融合变为全打 4 分。DeepSeek 报 19 只手指融合、3 只手糊成块、2 只模糊、7 只无错误、1 只不确定。脸部有 4 处口牙异常，另有 2 张脸因分辨率缺少评分。这些是模型诊断，尚无独立脸手人工标注。

新版只做离线筛查。严重结构、手指融合、掌指糊成块、眼口变形等最高 1 分，明确的一般错误最高 2 分，正常遮挡或证据不足单列。两端严格整图分都退化为全 1 分，不用于 RL 排序。原训练签名、线上奖励与 checkpoint 未改动。两端的 32 份结果均已复核；DeepSeek 有 3 份回答从原始回执去除 Markdown 外层后通过相同校验。首次输出上限 6144 tokens，截断后只对未完成项改用 16384。49 次请求含重试，共 275080 tokens，按项目账本费用上界 1.609308 元。没有核对实际账单。

离线检查使用下文 PowerShell 变量 `$exp`、`$round` 和 `PYTHONPATH`。在本地运行 `python "$exp/scripts/strict_rejudge.py" $round "$round/strict-20261213T121155"` 可验证图片和输入哈希。生成报告的命令为 `python "$exp/scripts/strict_report.py" "$round/strict-20261213T121155"`，仅适用于尚未生成报告的副本。结果保存在同级的 `comparison.json` 以及两个模型目录各自的 `verified.json`。

从服务器工作目录使用 `PYTHONPATH=strict-20261213T121155 ~/nihaochen/envs/qwen21/bin/python strict-20261213T121155/delivery/scripts/strict_rejudge.py output/round-01 新目录 --backend qwen` 复跑本地模型，运行前只暴露一张有足够余量的 GPU。仅在授权范围内显式选用 `--backend deepseek` 才会调用外部接口，密钥由环境变量或隐藏输入提供。重跑用新目录并重新确认预算。原始快照保留首次运行和格式重试日志，最终以 `verified.json` 为准。

## 查看结果

服务器工作目录为 `/data/shangguanrz/pic-edit-experiments/RL/单样本双人闭环rollout/runs/qwen-compare-20261213T110606`。本地对应 `output/qwen-compare-20261213T110606/round-01/`，下文相对路径以这一轮为起点。双击 [评分对照页](output/qwen-compare-20261213T110606/round-01/comparison/review.html) 查看 8 张候选，点开区域名查看双方的判断依据。完整图片、回执和模型权重不进 Git。

- `catalog/` 提供源图 A 和 SDPose 目标骨架。输入目标真人图 B 不发给外部评分器。
- `rollout.attempt-01/rollouts/` 保存初次评分细则、候选图、采样记录和 `credit.json`。服务器保留完整轨迹。首次尝试在分区梯度诊断中断，未执行优化器更新。
- `comparison/deepseek.json` 保存 DeepSeek 的逐图结果、图片哈希、评分细则及费用。两份 `*-inputs.json` 记录预处理后像素哈希。两端独立重建了 8 组输入，每组含 A、姿态、生成图、4 个手部裁剪、2 个脸部裁剪和交互裁剪。80 项 RGB、尺寸与标签全部一致。两端采用相同任务文本与细则，本地模型通过提示词读取 JSON Schema，DeepSeek 使用 API 的结构化输出。评分器版本分别参与细则签名。
- `comparison/summary.json` 保存配对均值、平均绝对差、同分数、跨越缺陷阈值的分歧数与门槛复算。只统计各自首份有效初评，不把 Qwen 的低分复评当成新候选。两端使用离散 0–4 分，分数越高越好。

## 评分结论

| 维度 | 配对数 | Qwen3-VL | DeepSeek Flash | 同分数 |
|---|---:|---:|---:|---:|
| 整图 | 8 | 2.000 | 2.375 | 5 |
| 手 | 32 | 2.125 | 2.500 | 12 |
| 人脸 | 16 | 4.000 | 3.500 | 8 |
| 身体 | 16 | 4.000 | 2.938 | 3 |
| 双手交互 | 8 | 0.000 | 2.000 | 0 |

Qwen 全部整图打 2 分，28 对排序均有平局，无法比较排序相关性。种子 48 的四只手均为 3 分，其余 7 张全为 2 分。DeepSeek 把 42、44、45 评为 3 分，其余 5 张为 2 分。32 个手部判断有 20 个在“明显缺陷或更差”（≤ 2）这一界线上出现分歧。四只手的裁剪最窄只有 13 像素，应结合原图看细节。

用同一组 SDPose 候选区域复算，置信度至少 0.5，有效候选至少 4 张，归一化分数标准差大于 0.05。Qwen 的 4 个手区通过，DeepSeek 的 9 个人物和交互区域全部通过。区域数只反映组内可区分性。训练只使用 Qwen，未用 DeepSeek 更新参数。Source A 背景支持不可用，背景未计入这 9 区，也不能用表观背景分代替背景奖励。

目检发现 42、45、46、47、48、49 都有原图侧伸腿或裤腿残留。44 和 45 的整图分在两端分别相同，但 45 右侧人物明显多腿。建议先对这类结构错误做独立标注与校准。只看整图分无法筛掉这些错误。

## 一轮闭环结果

服务器 `snapshot-replay/` 对应训练代码 `9ad4dd86`，先修复固定种子 PNG 与 RGB 两种哈希混用，再修复分区梯度回放配置。续跑 `rollout.attempt-02/` 的 8 张图、细则和 `credit.pt` 与首次尝试哈希一致，16 次本地初评与复评全部命中缓存。24 条回放的首次偏差为 0，梯度范数 0.002731，LoRA 相对 L2 变化 0.001166。冻结参数未变，更新后重载一致。权重在该目录下的 `checkpoint-000001/pytorch_lora_weights.safetensors`，SHA256 为 `607fefe85c78c449003be78f06ec941859e1d4177b835954d9ec28fec51fad0d`。这是单样本机制验证产物。

种子 42 的双手交互连续 3 次评为 0 分。纠错使用种子 10042，原始提示词重新生成、增加通用质量提示词、增加具体错误描述和修复提示词、修复提示词＋失败图片、修复提示词＋失败图片＋局部蒙版五组的交互增益都是 0，均低于 0.75。批准 0 条，未跑 SFT 或蒸馏。历史 `correction.stage.json` 的 `approved_arms` 误列了所有尝试方法，实际批准数以 `summary.json` 和已提交数据集为准。新代码只汇总有训练资格的方法。

独立评估只换了种子，仍是同一对人物。[前后对照图](output/qwen-compare-20261213T110606/round-01/eval.attempt-01/groups/xhs_two_rl_vpair_1351_692ecf82/preview.png) 的 initial 和 rl 分别与训练阶段固定图逐字节一致。两侧各检出 2 人，Body17 OKS 从 0.927337 变为 0.927252，PCK@0.02 同为 0.941176。两侧各缺 1 人身份匹配，手部合理性可评分数均为 0/4。RGB 平均绝对差为 0.661/255，原姿态残留的腿部仍清晰可见。不能据此认为质量提高。

本轮按原签名保留背景缺失值。源图宽 720 像素，PNG 右侧补边后宽 736，旧逻辑将补边计入有效宽度，记录 `content_aspect_mismatch`。修复 `e3843207` 后，使用清单原始有效矩形和两张前景掩码离线重算 15 张图，背景支持 250704 / 394944 像素。固定图 Source A 背景奖励从 0.553887 变为 0.553989，见 `comparison/background-replay.json`。复算未回填训练或改变纠错结论。服务器在工作目录执行 `PYTHONPATH=bg-check ~/nihaochen/envs/qwen21/bin/python scripts/rescore_background.py output/round-01` 可在新副本复算，已有同名结果时拒绝覆盖。修复后的快照通过 283 项 Semantic RL 测试，未用修复后的背景奖励重新训练。

## 复核与上游

父权重来自 Semantic RL Stage 2 Spatial → Stage 4 SFT-b → Stage 5 Joint 第 3 步。SHA256 为 `fc81eeb118d2124f21290c7e1e89133ea7278b47a4e4f60a365174e9568217f0`。Qwen-Image-2.1 基座的 24 文件清单 SHA256 为 `12075ae6ef2eed213190c27893db7816893dcc409ba2094a6bd6b8a90db51139`。本地评分器复用该基座的 Qwen3-VL 文本编码器及处理器。未单独评估独立发行的 Qwen3-VL Instruct 权重。初评种子 42–49，画布 544 × 736，固定评估使用另一个种子 20261212、20 步。姿态估计为 SDPose-Wholebody + YOLO11x。

从本地仓库根目录运行以下 PowerShell 命令进行离线复核。只运行第一条 Python 命令可检查文件和签名。第二条重新计算统计并打印，保留已存在的报告。

```powershell
$env:PYTHONPATH = "."
$exp = "experiments/xiaohongshu-dual-single-sample-closed-loop-rollout"
$round = "$exp/output/qwen-compare-20261213T110606/round-01"
python "$exp/scripts/compare_judges.py" $round
python "$exp/scripts/compare_judges.py" $round --report
```

旧版 `compare_judges.py` 只有 `--live` 会外发本批指定素材，已有批次结果时拒绝重发。DeepSeek 使用官方 `deepseek-flash`，密钥由进程环境或隐藏输入提供。12 次请求含 3 次截断及 1 次结构校验失败后的重试，最终 8 份有效。119701 tokens，项目账本按峰价估计上界 0.563835 元，预算 12 元，未核对实际账单。服务器原始 `input/config.yaml` 和 `scripts/run_closed_loop.sh` 仍含旧目录名，不能作为此次实验的入口。
