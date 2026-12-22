# 人脸手部空间强化学习五组消融

五组使用同一套 Gemini 脸手评分，比较 Spatial GRPO 与 Face-Hand Spatial DiffusionNFT 在双人姿态编辑中的表现。第一阶段只更新 DiT LoRA。每臂计划 10 次有效更新，正式候选和验证均为 40 步。

**交接状态 · 2026-12-21**　数据目录已产生，五组训练入口待接通。尚未执行新版 Gemini 真实校准或五组参数更新。接手先看[第一阶段任务书](../../docs/人脸手部空间强化学习第一阶段任务书.md)。

## 已有材料

- [scripts/prepare.py](scripts/prepare.py) 读取配对、Q4_K_M 提示词和 SDPose 关键点，初筛后在原始尺寸用 SDPose-Wholebody、YOLO11x 及前景分割逐对复核。两阶段分别写新文件和新目录。
- [训练内核](../../src/pose_control/qwen21_semantic_rl/face_hand_train.py)、[奖励分配](../../src/pose_control/qwen21_semantic_rl/face_hand_credit.py)、[数据池](../../src/pose_control/qwen21_semantic_rl/rollout_bank.py) 为可单独测试的模块。旧 `spatial-rl` 在新版开关打开时会拒绝运行，不能将其当成五组入口。
- [核心测试](../../tests/test_face_hand_phase1.py)与[组评测试](../../tests/test_semantic_rl_face_hand_judge.py)可在仓库根目录通过 `python -m pytest -q tests/test_face_hand_phase1.py tests/test_semantic_rl_face_hand_judge.py` 运行。

## 本轮数据结果

服务器 `sg` 上的目录为 `/data/shangguanrz/pic-edit-experiments/RL/人脸手部空间强化学习五组消融-20261220/phase1-20261220T101953253Z`。目录内 `base/` 是数据准备时的代码快照，缺少后续新增的训练模块。

| 证据 | 读法 |
|---|---|
| `audit/pool2.json` | 9,973 条配对中有 1,365 条通过第二版初筛，尚需原图复核 |
| `audit/native-v1.log` | 审查到第 450 个候选后因配额不足结束。保留报错与已生成的条件 |
| `native-v1/pool.json` | 训练 63 对近景、22 对全身，验证 20 对近景。距训练准备目标还缺 7 对近景、8 对全身，`ready=false` |

105 份入选 manifest 的文件摘要与数据池一致，训练与新增验证之间 note 和 RGB SHA 的交集均为 0。该结果尚不能证明人物身份互斥。当前筛选只保证近景和全身总配额，细分场景仍需核查。

在服务器上只读核验本轮记录：

```bash
R='/data/shangguanrz/pic-edit-experiments/RL/人脸手部空间强化学习五组消融-20261220/phase1-20261220T101953253Z'
cd "$R" || exit 1
sha256sum audit/prepare2.py audit/pool2.json native-v1/pool.json
tail -n 12 audit/native-v1.log
```

## Glimmer 1.5 30B Q8_0 离线复评（2026-12-22）

保留 Gemini。用 `phase1-calibration-20261221/judge_1345_v2/treatment_20img` 的同一组 8 张候选和 20 张输入图复评。输入文件逐项核对 manifest SHA256，Gemini 原答通过 12 月 21 日快照的校验器和分数、排序计算。Glimmer 通过本地 API 接收图片，替换了读图工具指令，提示中附上 JSON Schema。每图最多 1024 个视觉 token，未测试提高上限后的表现。

- 完整评分用时 433.0 秒，历史 Gemini Helium High 用时 415.5 秒。Glimmer 的 JSON 可解析，但 C02 的 p1 左手标了 `fused_fingers` 又给 2 分，超过 1 分上限。原答中 7 张并列整体第一，p1 的脸全部并列。校验失败，未写入训练奖励。
- 另用简化提示强制排序，用时 36.4 秒。整体第一名 Glimmer 选 C07，Gemini 选 C08。排除 Gemini 并列的 1 对，其余 27 对中 16 对方向相同。只有一个任务组，无法据此估计总体准确率。18 图对照只检查了输入和 Gemini 原答。

在 sg 上执行以下命令。服务已启动时跳过启动行。脚本使用独立的 580.178.04 用户库，限定 GPU 2，只监听本机 18302 端口，未设自启动。Codex CLI 0.160.0 通过独立 CODEX_HOME 访问本地模型，使用默认模型元数据，已测文本回复和单图人数。批量复评直接调用 llama.cpp b13595。

```bash
cd /data/shangguanrz/tools/glimmer-20261222
curl -s http://127.0.0.1:18302/health
# 仅在服务未启动时运行
IMAGE_MAX_TOKENS=1024 nohup bash glimmer_gpu2.sh >"server-$(date +%s).log" 2>&1 </dev/null &
bash glimmer_codex_local.sh "只回答 OK"
~/nihaochen/envs/qwen21/bin/python glimmer_replay.py rank
~/nihaochen/envs/qwen21/bin/python glimmer_replay.py full
```

权重目录为 `/data/shangguanrz/models/Muse-Glimmer-1.5-30B-Q8_0`，来自 [ggml-org 固定版本](https://huggingface.co/ggml-org/Muse-Glimmer-1.5-30B-GGUF/tree/4d7120d7c9272fb8b6a99856c30d1a551dcbc2aa)。启动脚本核验主模型和 mmproj 的 SHA256。复评结果位于服务器本实验的 `glimmer-20261222/`，每次新建目录，保留提示词与原答。只在相应模式校验通过后写入 `comparison.json`。

## 脸、左手、右手独立评分（2026-12-22）

继续用 Gemini 做组内评分。5 组 40 张候选中，双方都有整数分的 224 处局部里，Glimmer 给了 208 个满分。Gemini 分出高低的 90 对脸，Glimmer 全部打平。手部 253 对中同向 46 对、反向 7 对、并列 200 对。配对限同任务、同人、同一部位。Gemini 是历史参照，未做人审。

本地打开 `report/Gemini与Glimmer脸手评分对比.html`，可按分差筛图并展开 Gemini 细项。服务器原始记录在本实验的 `脸手分区独立评分对比-20261222/`，含 `review.html`、输入索引、PNG 和逐次回答。含人物图片的报告不进 Git。

这轮用上次校准组和 A 组 U02–U05。每次看 8 张同部位裁剪，脸另附源脸。29 次请求共 593.9 秒。U04 的 P2 右手缺 8 张裁剪，另有 8 处 Gemini 未评分。Glimmer 每图上限 4096，实际按尺寸编码。两边上下文和输出格式不同，不能把差异单独归因于 token 上限。

将下列脚本及 `roi_report.html` 放在 sg 的 `/data/shangguanrz/tools/glimmer-20261222`。此次服务使用同内容的 `gpu2_4096.sh`。已有结果可直接用最后一行另存报告。全量复跑先给两个 Python 脚本指定相同的新输出目录，保留旧文件。

```bash
cd /data/shangguanrz/tools/glimmer-20261222
P=~/nihaochen/envs/qwen21/bin/python
# 仅在服务未运行时启动，否则用现有 4096 服务的 PID
nohup bash glimmer_gpu2.sh >"server-$(date +%s).log" 2>&1 </dev/null &
pid=$!
export GLIMMER_ROI_DIR="/data/shangguanrz/pic-edit-experiments/RL/人脸手部空间强化学习五组消融-20261220/脸手分区复评-$(date +%s)"
"$P" glimmer_roi.py prepare
# 将对应服务的 PID 写入新输出目录下的 pid 文件
echo "$pid" > "$GLIMMER_ROI_DIR/pid"
"$P" glimmer_roi.py run
"$P" build_roi_report.py "review-$(date +%s).html"
```

## Codex CLI 调用 Glimmer 同组盲评（2026-12-22）

打开 `report/Gemini与Codex-Glimmer同组盲评.html`。默认显示 C07，P2 左手的两份原评分别为 1 分和 4 分。8 张候选的 48 处脸手评分中有 18 处同分。Glimmer 对 C04 的交互错误分类未通过校验，结果仅用于诊断。Codex 事件记录无法逐张确认读图路径。

重建这份报告时，在服务器校准组 `phase1-calibration-20261221/judge_1345_v2/treatment_20img` 下打包 `judge_workspace` 和 `judge_results/response_raw.json` 为 tar。运行 `python scripts/build_codex_group.py 输入.tar report/Codex-Glimmer同组盲评-163459.json 新报告.html`。模板 `scripts/codex_group.html` 仅适用于这两份原答。含图片的报告和原始评分留在本地。

## 逐手盲评与伸指核对（2026-12-22）

打开 `report/32只手逐图对照.html` 可一次浏览 32 张局部图，点击任一张查看候选整图和三份原始评语。“低分分歧”筛出 Gemini 给 0–2 分而单手盲评给 3–4 分的 6 例。保留上述同组盲评和下述逐手盲评的两份 HTML，在实验目录运行 `python scripts/build_hand_sheet.py` 可生成这份离线总览。

打开 `report/Glimmer逐手盲评与伸指核对.html`，点击缩略图可并排看单手读数、旧组评和 Gemini 评语。上轮 Glimmer 把目视三指的 6 张都判为符合双指 V，Gemini 对这 6 张都标了手势不符。本轮在隐藏目标动作、每次只看一只手、最近邻放大 8 倍后，三指和双指各 6 张的读数都与目视相同。这 12 张特意挑了轮廓清楚的样本，无法代表全部 32 张。另有 10 张 Gemini 评分不超过 2 分，本轮仍有 6 张获 3–4 分。伸指数与结构分分开判断。

在 sg 用 Qwen21 Python 执行 `scripts/finger_blind.py 新输出目录绝对路径`，通过本地 Codex CLI 向 Glimmer 逐张送图。服务器本实验下的 `逐手盲评与伸指核对-20261222` 保存本轮输入索引、日志和 32 份原答。在该目录内将 `*.txt index.json` 打成 tar，回到本地实验目录，运行 `python scripts/build_finger_report.py report/Gemini与Codex-Glimmer同组盲评.html 本轮.tar 新报告.html`。模板仅适用于这组固定图片和旧评语。

## 手势读图对照与逐脸复评（2026-12-22）

打开 `report/Glimmer脸部与手势复评.html`，切换 P1、P2 和候选编号，对照源脸和四份评语。1345 组脸部整数总分与 Gemini 相同的有直接 API 9/16、Codex 组评 6/16、Codex 逐脸 7/16。历史两份 Glimmer 组评均未通过完整协议校验。没有人工真值，无法由同分率判断身份识别准确率。

共 60 次独立 Codex 请求，含 16 次逐脸、32 次单手和 12 次八手组评。8 倍放大后单张与八张的伸指计数有 1/32 处不同，八张加 V 提示后无变化，改回原尺寸有 8/32 处不同。四种设置对预选的 12 张清晰样本都数对。每种条件只测一次，未测随机波动或重演 20 图长上下文。

在 sg 用 Qwen21 Python 运行 `scripts/glimmer_focus.py 新输出目录绝对路径`。服务器本实验的 `手势读图对照与逐脸复评-20261222` 保存任务表、附件和原答。在该目录内打包 `jobs.json *.txt` 为 tar。将 `glimmer-20261222/treatment_20img-full-1797914223390402940/raw.json` 和 tar 带回本地，保留之前的同组盲评和逐手盲评 HTML。在实验目录运行 `python scripts/build_focus_report.py 原答.tar raw.json 新报告.html`。页面的结论仅适用该轮原始记录。

## Gemini 如何给一组双人动作迁移图打分

本地打开 `report/Gemini-A02.html`，点击图片查看原尺寸，Word 版为同名 docx。图文取自 A 组 U02 的真实更新。20 张评分输入中有 8 对整图与细节图，另有源图、目标骨架和两张对照板。C06 的 P1 右手期望分归一化为 0.2125，分项融合后的优势为 −0.9981。该组排名权重为 0。最初复评的 1345 校准组另见上文。

复现时以服务器本实验的 `phase1-run-20261221T0825Z` 为起点，将 `Rollout数据池/A_空间GRPO脸手联合基线/U02/attempt-0000/author4_pair_180_67f26705` 下的根级 JSON、private 和 judge_results 中的 JSON、judge_workspace 中的 manifest.json 与全部 PNG、advantage.png 和 0007/masks.png 按原目录结构复制到本地新目录。另将 `output/A_空间GRPO脸手联合基线/updates.jsonl` 复制到该目录根部。在新目录下用装有 python-docx 的 Python 运行 `python <实验目录>/scripts/gemini_a02.py <新输出文件前缀>`。脚本绑定该组 bank 摘要，核对分数、轨迹与更新贡献，输出 HTML、Word 和供检查的正文段落 Markdown。人物图片和含图文档不进 Git。

## 上下游

- 上游为[双人 Gemini 组评实验](../group-semantic-reward-rollout-20261214/README.md)的 Step 16 LoRA 和固定回归集。旧候选仅供明确标注的离线对照。
- 本轮保留五组独立权重、不可变 Rollout Bank 和同种子留出报告的设计。后续 Face-ID V2 与手部 Adapter 需另行通过 SFT 和独立评测。本目录当前没有可部署的五组权重。
