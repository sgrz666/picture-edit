# Qwen4 能否替代 Gemini 识别双人生成图的坏手

**建议保留 Gemini 逐图复核。先别用 Qwen4 Q8_0 的手部评分筛图或给 RL 分配奖励。** 对同一批 40 张图的 160 个手位逐图评分时，关闭思考的 Qwen4 给 7 个严重畸形手位都打了 3.90–4.00 分，满分 4。它没有补到 Gemini 漏检的那只手。Gemini 也对 18 个未标为严重的手位发出告警，需要逐一核对。

[逐手看图](report/逐手复核.html) · [缺指案例](report/逐手缺指案例.png) · [逐手 CSV](output/decisions.csv) · [主对照](output/summary.json) · [评分校验](output/protocol.json) · [最新组](output/recent.json) · [高思考](output/thinking.json) · [专项补测](output/controls.json) · [输入与耗时](output/audit.json)

看图页留在本机和 sg。首页是最新校准组。选择“盲标严重畸形”可逐手看 7 个例子，点整图可放大。页面需要同级的 `最新组/` 和上游[手部形态实验](../双人手部形态与画质分项评测-20261227/README.md)的 `report/assets/`。Git 中保留小表和脚本。

## 同图比较

从 [V2 六组实验](../双人RL奖励机制V2六组离线评分实验-20261222/README.md) 取前 5 个任务，每任务 8 张。每张图有 P1、P2 各自的解剖学左右手。V2 严重畸形盲标有 4 个融合、3 个缺指，其余 153 个未标严重。V3 另看指缝，有 8 个窄缝粘连、2 个明显融合、91 个指缝正常、59 个不可判。两种盲标分别使用。同一个缺指手位仍可有正常指缝。

| 模型与输入 | 严重命中 | 未标严重却告警 | 指缝异常命中 | 指缝正常却告警 | 不可判指缝上告警 |
|---|---:|---:|---:|---:|---:|
| Gemini 组评 | 1/7 | 6/153 | 1/10 | 1/91 | 1/59 |
| Qwen4 组评 | 1/7 | 1/153 | 0/10 | 0/91 | 1/59 |
| Gemini 逐图 C1 | 6/7 | 18/153 | 8/10 | 8/91 | 2/59 |
| Qwen4 逐图 | 0/7 | 0/153 | 0/10 | 0/91 | 0/59 |

表中计算能按手位绑定的原始告警。协议判为严重，或五档期望分 ≤ 1，都计为严重告警。组评只有一个主错误，按 `fused_fingers` 或 `merged_hands` 统计指缝告警。逐图另有 `fused_or_merged` 字段，可同时描述两只手融合。阳性弃答算漏检。阴性弃答保留在分母，不当作正确识别。Gemini 逐图在 101 个指缝可判手位上弃答 8 次，Qwen4 没有弃答。无告警时精确率未定义。

- **辅助 Gemini 的收益**。逐图两者取任一告警，严重仍为 6/7，指缝仍为 8/10。若要求两者都报警，命中均为 0。按图算，Gemini 逐图覆盖全部 6 张有严重手部问题的图，也标记了另外 11/34 张。把 Qwen4 当作调用 Gemini 的前置筛子，会漏掉这 6 张。
- **组评的唯一新增命中**来自任务 002 C01 的 P1 左手。Qwen4 报多指，盲标是融合，且这组违反严重缺陷的概率上限。两者组评告警取并集，原始命中为 2/7，多 1 次正常告警。只看双方组评校验都通过的 2 个历史任务，Qwen4 为 0/2。即使放宽到只看原始告警，这个新增结果也不能支持按异常类型自动扣分。
- **手指数与畸形分开看**。任务 002 C02 的 P2 左手挥手，V2 标为缺指。Gemini 看到 3 根伸直长指，Qwen4 填了 5，并给 4 分。在有伸直长指数量参考的 111 个手位上，Gemini 答对 93 个、弃答 3 个，Qwen4 答对 67 个、无弃答。数量不含拇指，不能用来代替畸形标签。

这批有 79/160 个手框与同图其他手框相交。排除这些手框后，Gemini 逐图严重命中 2/3，Qwen4 仍为 0/3。7 个严重手位和 10 个指缝异常都集中在任务 001、002。同一任务的候选相关，不能把手位当作独立样本。盲标沿用项目已冻结的独立视觉复核，未另请人工逐手复标。

**开启思考有没有用？** 看过基线后，选含全部严重阳性的任务 001 和 002 共 16 张，沿用逐图题面和输入，设置 high，思考预算 3072 tokens，总输出上限从 6144 提到 9216。16 次都实际进入思考，8 路并发用时 315 秒。能核对伸直长指数量的 48 个手位，Qwen4 从答对 24 个提高到 31 个，Gemini 答对 44 个。严重畸形仍为 0/7，指缝异常仍为 0/10。15/16 份答卷通过校验，任务 002 C07 的两处评分与概率分布冲突。该补测只用于解释漏检。

## 能否直接接入 RL

**最新组**用 12 月 29 日重新校准的第 1 组 `pair_379_680ce28c`，40 步 ODE，已验收 bank 的 SHA256 为 `a8da0bf3198f1ee3657c8e0451a614f48761fb583eba99691debaf2f39b3cf62`。原评分签名是 `gemini_nft_scorer_v4 / 2efd581d1f587b5281490182639799f2eb37bab57a23fa07a720ed6a0784f6fe`。不使用校验失败的第 2 组，也未重提任何 Gemini 请求。

最新组 C01 中，右侧人物左手贴脸、右手下垂，肘后还有一只举金色手机的手。Gemini 在 8 个候选中均给 P2 左手报 `extra_hand`。Qwen4 组评在同一手位 8 次都报 `fused_fingers`，另跑整图专项 8 次都判无严重结构异常。这一组没有独立盲标，不能当作 8 个新的准确率样本。

**格式与打分**。Qwen4 组评 2/6 组通过 JSON Schema 和项目语义校验，Gemini 归档为 6/6。Qwen4 有三组严重分数或概率不合规，一组把正常遮挡标成了可评。5 个历史任务乘 4 个手位，共 20 组同手比较，Qwen4 有 14 组的 8 个期望分完全相同，Gemini 为 0 组且另有 1 组可用分少于两个。上述统计含未通过校验的原始答卷，仅衡量分数区分度。

逐图重验时 Qwen4 为 40/40，Gemini 为 37/40。Gemini 任务 005 的 C03 多了一个计数字段，C04 和 C05 的交互分格式不符，四手所需字段可读。只算双方都通过的 37 张，Gemini 严重命中仍是 6/7、误报 17/141，Qwen4 是 0/7、0/141。历史记录曾将任务 001 C01 的关节变形判为违反严重上限，冻结的 V2 函数重验通过。两端统一按本次重验统计。

**排序也难代替 Gemini。** 每个严重手位与同一任务、同一解剖位置的非严重候选两两比较，共 [47 对](output/rank.json)。Qwen4 逐图有 18 对给严重手更低分，18 对打平，11 对排反。Gemini 逐图有 40 对给严重手更低分，1 对打平，2 对排反，4 对缺分。组评下 Qwen4 打平了 36 对。这里比较的是原始期望分，未经奖励聚合，没有拿它模拟或执行训练更新。

## 小裁片和整图能帮上什么忙

在 V3 全量 80 张图的 320 个原始手框上，22 个指缝异常中有 4 个明显融合，172 个正常中有 64 个正常并指，另有 126 个不可判。Qwen4 单独看手的五分类命中 0/22，对正常告警 1/172，对不可判告警 2/126。把每图最低视觉预算提到 1024，逐条请求 SHA 不变，含题面的平均输入从 245 增到 1236 tokens。第二次没有任何异常告警，仍为 0/22。放大输入不能恢复原图没有的细节。

整图专项仅看生成图和双人约束，命中 3/15 张严重全身结构异常，其他 65 张没有告警。任务 008 的 C02、C03 报断开手臂，任务 009 的 C05 报多余人物。与 Gemini 有同图记录的前 40 张中，整图专项未命中 3 个异常，也没补到 Gemini 漏检。

**人数复核值得单独验证。** 任务 009 的 8 个候选中，Qwen4 在证据里都写了三或四位主体，结构化错误类型只报了 1 次。看过答案后额外匹配文字中的人数冲突，全量命中变成 10/15。新增 7 张都来自同一个任务。排除该任务，两种方法均为 2/7。这个事后检查没有独立验证，不能把 10/15 当成原始性能。后续可在新任务上让模型独立输出主体数，由程序与要求的人数比较，冲突交 Gemini 或人工核对。

任务 009 C04 能看见四个人。原盲标备注将同组均写成三个人，本次只沿用其“存在多余人物”的二值标注，没有用这段备注评估精确人数。

## 版本、输入与复跑

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) 原生支持图片。[HandVQA](https://arxiv.org/abs/2603.26362) 测的是手部关节空间关系，不能推算生成图畸形检出率。本次跑 [ggml-org Q8_0](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) 后训练模型及视觉编码器，共 49,618,160,064 字节，源模型和转换版本、三个分片与视觉编码器的 SHA256 见[锁文件](data/model.lock.json)。只从 sg 的 `/data/shangguanrz/pic-edit-models/手脸异常评测/Qwen4-35B-A3B-GGUF-Q8_0/3491e7cd` 加载。上层有第一次传输未完成的分片，不可加载。没用 MTP、LoRA 或额外结构模型。未测 BF16、FP8 或训练后的表现。

以仓库 `2fc8c580` 和 sg 校准快照 `5dcdfee3` 为依据。没有重新生成候选、估计骨架、训练或改动在线奖励。Gemini 用 `gemini-helium-high` 历史记录，组评为 `agy-1.5.30`。Qwen4 用 llama.cpp b13595、RTX 6000D、温度 0、seed 20261230，基线关思考。保留每组原题、原细则和 schema，将工具读图换成按序内联无损 PNG 并启用约束解码。视觉编码器内部仍会按模型规则分配图像 token。两端输入文件一致，工具、解码与推理预算不同。

- 组评每组传源图 A、目标骨架、脸和手两张板、8 张完整图及 8 张细节图。逐图每次传源图 A、目标骨架、完整图和 10 张独立局部图。两套评分都不读 GT 原图 B。单手和整图专项不看源图或骨架。图版中的 GT 只供展示，任务 008、009 缺 GT 路径。目标骨架是历史姿态条件，也供组评和逐图评分参考。
- 组评 6 组耗时 663 秒，逐图 40 次耗时 468 秒，单手默认与 1024 两轮各 320 次分别耗时 124、197 秒，整图 88 次耗时 63 秒。以上是模型就绪后的批次墙钟时间，各使用一张卡，依次为 2、4、4、8、6 路并发。Gemini 是异时归档，无同机同并发的费用或速度对比。
- CSV 的 `gg/qg` 表示 Gemini/Qwen4 组评，`gs/qs` 表示两者逐图。空值是无记录或未答，结合 `valid`、`visibility` 与任务号区分。任务 006–010 只有本地专项。

仅复算主表时，在本目录运行 `python -X utf8 -B scripts/metrics.py output/decisions.csv`。用 `python -B -m pytest -q tests` 检查分母、配对与归档。服务器完整实验位于 `/data/shangguanrz/pic-edit-experiments/RL/Qwen4与Gemini双人手部异常识别基线对照-20261230`，原始答卷、日志及图片不进 Git。下列命令在该目录执行，先选择新名称和空闲 GPU。已有清单可直接用，只有在同层新建实验副本且没有清单时才执行 `python3 -B scripts/freeze.py`。仅在空权重目录尚未创建时使用 `python3 scripts/weights.py --download`。

```bash
set -eu
PY=/home/shangguanrz/nihaochen/envs/qwen21/bin/python
name=$(date -u +%Y%m%dT%H%M%SZ)
python3 -B scripts/run.py "整组-$name" group --gpu 2 --port 18432 --ctx 114688 --parallel 2
python3 -B scripts/run.py "逐图与原裁-$name" single roi --gpu 1 --port 18431 --ctx 24576 --parallel 4
python3 -B scripts/run.py "原裁1024-$name" roi --gpu 1 --port 18431 --ctx 4096 --parallel 8 --min-image-tokens 1024
python3 -B scripts/whole.py "整图-$name" --gpu 2
python3 -B scripts/run.py "高思考-$name" single --end 16 --gpu 2 --port 18432 --ctx 24576 --parallel 8 --high
a="data/answers-$name.json"
"$PY" -B scripts/collect.py "$a" "output/整组-$name" "output/逐图与原裁-$name"
python3 -B scripts/metrics.py "$a" "output/对照统计-$name"
python3 -B scripts/rank.py "output/对照统计-$name/decisions.csv" "output/对照统计-$name/rank.json"
python3 -B scripts/controls.py "$a" "output/原裁1024-$name" "output/整图-$name" "output/补充对照-$name"
python3 -B scripts/audit.py "output/对照统计-$name/audit.json" "output/整组-$name" "output/逐图与原裁-$name" "output/原裁1024-$name" "output/整图-$name"
"$PY" -B scripts/thinking.py "$a" "output/高思考-$name" "output/思考对照-$name"
python3 -B scripts/review.py "$a" "output/补充对照-$name/evidence.json" "output/思考对照-$name/high.json" "report/逐手复核-$name.html"
```
