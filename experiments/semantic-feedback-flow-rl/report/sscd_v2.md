# SSCD V2 训练与独立评估

服务器实验根目录为 `/data/shangguanrz/pic-edit-experiments/RL/semantic-feedback-flow-rl/runs/sscd-v2-20261215T102505Z`。此记录区分训练集诊断与留出收益。实际训练使用 Qwen21 环境与 GPU 2，未更改基座。原 `E1` 会话中断，只留下一步更新记录。以下使用新目录 `E1b`，从相同初始化重跑。

## E1 手部 Corrector

Stage 2 spatial → Stage 4 SFT-B → Stage 5 joint → 分组 RL 0、1、2、3 步。Stage 5 来自机制试跑，本次沿用后续分组实验已提交且通过回放核验的第 3 步作为初始化。不能由此推定上游有生成收益。核验了分组分支每一跳的 checkpoint 提交与文件 SHA。实验根下 `audit.py` 和 `chain.py` 记录核验逻辑。

- Student 初始文件为 `/data/shangguanrz/pic-edit-experiments/RL/group-semantic-reward-rl/gpu1-resume-20261215T0425Z/to-05/checkpoint-000003/pytorch_lora_weights.safetensors`，SHA256 为 `5afa497ccfaeb77a61223d444399cc6eddafb36e7e5198a80d21023716628540`。
- Qwen manifest SHA256 为 `12075ae6ef2eed213190c27893db7816893dcc409ba2094a6bd6b8a90db51139`。
- Stage 3 `stage3-segmented-full-20261211T132246Z/corrections.jsonl` 的 SHA256 为 `2bcb4e6587a21a3180672dedbc6ea549da0e7ba28cefcca20279a11ddfc031c1`。原清单中的绝对路径早于 RL 目录迁移。重定位后逐个复核图片、掩码摘要，保留 6 条中的 4 条手部修正对，其中一条失败图同时有 A4 和 A5 两个目标，共 3 个不同条件。
- `E1b/hand-corrector/checkpoint-000004/pytorch_lora_weights.safetensors` SHA256 为 `585cc9019657bb9775be4aa39b1b883a3eca18df2e37a791144ad388ac88d191`。基座冻结与重载通过，峰值已分配 CUDA 显存 35,483,650,560 字节。4 次梯度范数分别约 0.01672、0.02539、0.01166、0.01563。逐步记录在 `E1b/hand-corrector/update-*.json`。

重载出图用训练案例 dual-004-candidate-004，固定为 6 步。独立检查脚本按失败图的目标手框裁剪三张图。对比受 seed、采样与训练重用影响，不能用于正式证据。

| 图像 | Pose OKS | 人物 1 ID 余弦 | 人物 2 ID 余弦 | 左手可见关节 |
|---|---:|---:|---:|---:|
| 原失败图 | 0.8594 | 0.5846 | 0.3716 | 21 |
| 语料修正图 | 0.9513 | 0.8211 | 0.6131 | 20 |
| Corrector 重载图 | 0.9163 | 0.4775 | 0.3827 | 20 |

同一 23×52 像素手框内，三张图的 SDPose 手部结构诊断均为 `hand_too_small_to_judge`，背景支持区域不足，均保留不可评估状态。重载图第一人身份余弦比原图低约 0.107，不能据姿态改善宣称手部获益。裁剪见 `E1-diagnostic/*-hand.png`，原始记录 `E1-diagnostic/diagnostic.json` SHA256 为 `df80b6ca373231ca6087190e629343f2feb6d3d4cbf418c989a4b789361a0a1a`。在实验根可运行 `PYTHONPATH=. ~/nihaochen/envs/qwen21/bin/python sscd_reload_check.py --teacher-dir E1b --manifest ../stage1-data-20261211T112821Z/manifest.json --sdpose-python "$sd" --output E1-diagnostic-new`，其中 `sd` 见下文。

本地保存了[完整 E1 训练记录](../output/sscd-v2-20261215/e1-run.json)和[独立诊断](../output/sscd-v2-20261215/e1-diagnostic.json)。本地 Semantic RL 加画布契约共 479 项通过、2 项跳过。GPU 环境对 `test_semantic_rl_distill_v2.py`、`test_semantic_rl_token_layout.py`、`test_semantic_rl_checkpoint.py` 复测 37 项通过，含本地跳过的两项。测试中的蒸馏反向与断点对比使用小模型和模拟评分，不能充当真实 Student 更新验收。

## E2 / E3 设计

`screened.json` 的 SHA256 为 `21b78a0bdc7c705e2ad5f1bfa28b8159c7cd5611490693656bf0cacf180c3435`。取 60 个不同于分组 RL 训练笔记的真人条件（原 32 个留出，补充 28 个）与 20 个排除历史训练对的合成条件。以 Source 和 Pose 内容摘要组合去重。不同条件可能来自同一视频，不能解释为 80 个独立人物。

每组 8 个 10 步 ODE 输出，固定原始顺序，取首个满足可见性、置信度、定位和诊断要求的坏例。每个错误的 A0、A1、A5、Corrector 各 1 个相同 seed 的候选。速度干预重用 Y0 初始噪声，共 3 个普通速度窗口和 3 × 3 个残差窗口与 gamma 组合。普通速度 middle 随 E2 比较，其他干预按区间盲评。所有方案使用相同评分标准，分组上下文不同可能影响 Gemini 分数。Transition 方法必须另有对应的独立干预证据。

每组目录的 `review/` 保存原始评分，`E2/`、`E3-*/` 保存对照图、手部裁剪、热图、独立指标与质量门。只有写完 `study.json` 才算该组完成。全部组完成后按方法写入独立证据，至少 64 个有效独立条件，Corrector 和 Intervention 两道门均通过且有人工抽检才可以启动 E4。未通过时不启动 E4、E5、E6。

首次运行 `E23` 的 8 张图已评分，随后因 60×46 覆盖率网格与 2760 个一维 token 不匹配而中断。保留全部图像和 Gemini 原始回执。修复后按行展开覆盖率。[首组复核](../output/sscd-v2-20261215/mask-audit.json) 逐张检查图像和轨迹 SHA、11 个状态及几何定位。960×736 画布中 2700 个有效 token，右侧补边 60 个。4 个左手低分候选中只有 seed 46 有有效几何支持（6 个 token，连续评分 0.80），其余 3 个检测缺失。该复核不计入正式证据。

修复版以 `2254fced` 为底，在 `study-v3` 中运行。目录 `E23b` 沿用清单与 seed，通过 `--prior ../E23` 继承已消耗的 79,194 tokens。实验状态由服务器文件决定。在实验根查看 `tail -f E23b.log`、`find E23b -name study.json | wc -l`。只有 `E23b/velocity-*.json` 和 `E23b/residual-*.json` 的完整汇总可交给证据门。

### 首个完整配对结果

`E23b/group-0000/study.json` 的 SHA256 为 `9a4dca7c4a7dfb909ea39e3627f908c3e208bd546916235bb5302931552a18e0`。重跑后 8 张画布 SHA 与 E23 逐一一致，8 条初评都命中缓存。seed 46 的左手是第一条符合定位条件的错误。A0、A1、A5、Corrector 的修正后目标均不可比。Corrector 修正后目标判为正常遮挡，背景分下降 0.0956，超过允许的 0.03。早期普通速度干预与三档早期残差干预均有左手增分 1.40，右手下降 0.50，未通过非目标区域保持门。12 个速度干预均未通过本例质量门。

现行稳定优势判据要求每个对照都能完整比较，因此本轮即使后续案例全部改善也无法满足正式开训要求。保留该失败样本。其余条件仍用于分析可比率、退化原因和分阶段效果，不把不可评价的手换算成零分。单例不代表整体有效性。

实验根执行 `python3 sscd_progress.py E23b` 可查看已完成组的通过数、有效比较数、连续改善中位数和失败原因。脚本不写训练证据。相同案例只统计一次 A0、A1、A5 和 Corrector。

### 同组盲评复核

第 2 组 `author3_video_rl_vpair_1291_68fa2396` 首次评分时 Y0 左手为 0.85，晚期残差三档均为 3.80，服饰从 4 降至 3。实际手框内的 RGB 平均绝对差仅为 0.478、0.620、0.745（8 位像素）。使用相同四张图和相同 rubric，将原图和三张干预图放入一个匿名工作区后，四张图的手部均为 2.90，服饰均为 3。原先的 2.95 分增益未复现。这一次复核无法区分分组上下文与 Judge 随机波动的贡献。

[复核摘要](../output/sscd-v2-20261215/paired-1.json) 保存逐图 SHA 与误差；服务器 `paired-1/paired` 保留盲评原始回执。复现用 `scripts/sscd_same_group.py --run ../E23b --index 1 --window late --pilot "$pilot" --sdpose-python "$sd" --output ../paired-new`。该诊断消耗 70,077 tokens。正式流程改为 `same_workspace_y0_v1`，每个比较工作区都加入匿名 Y0。原始 8 张诊断只用于选区与纠错条件。禁止将 E23b 旧协议与新结果合并。

### 正式同组协议 E23c

E23b 完成 2 个条件，第三组的初始评分保存后停止旧协议。E23c 从同一清单第一组开始。快照 `study-v4.tar` 来自 `d91068c7`，SHA256 为 `25162f4a267113e86f6bbb3374045749beeeefb6faad39d69fc78d6beb7c5102`。新协议保留原始选区、失败图和绑定摘要，修正后只比较相同工作区内的原图与候选。初始评分命中缓存时仍按 SHA 复核文件。所有组独立汇总，旧版结果不能计入。

前两次主运行已报告 891,269 tokens，单独复查 70,077 tokens，累计 961,346 tokens 计入同一预算。E23c 完成首组的初评、E2、早期和中期比较，晚期评分的 3 次请求均返回 `visual_network_exit_1`，没有形成完整证据。

### 12 月 16 日网络恢复

E23d 在送评前停止，服务器旧 pilot 追加的相对读图路径与当前评分器要求的绝对路径不兼容。E23e 使用 `study-v6`，网络选择逻辑来自当前仓库 `experiments/group-semantic-reward-rollout-20261214/scripts/resume_48.py`，只读二进制来自原 pilot。每次未命中缓存的请求前重新核验网络，失败时最多等待 6 小时。服务器实测 `sscd_study.py` SHA256 为 `67353339cd654ab3bbb602b0ca2e6b044a84db244ff26c3ce66b68a79a414b8c`。继承的已报告总用量为 1,226,796 tokens。失败会话可能无用量回执。

首组 24 张画布（8 张 Y0、4 张 Teacher 对照、12 张干预图）与 E23c 的 SHA 逐一相同。初评、E2、早期和中期比较共 4 个工作区命中缓存。E2 的手部连续改善为 A0 和 A1 各 0.10、A5 和 Corrector 各 0.00。早、中期的 8 个干预也都为 0.00，均未达到最低 0.75。观察值只覆盖已通过回执校验的工作区，未完成的条件不得计入正式通过率。

在服务器实验根目录查看 `tail -f E23e.log` 或 `python3 sscd_progress.py E23e`。正式证据只读取同协议完整汇总，不能把历史组分数拼入。加入路由测试后的本地回归为 488 项通过，2 项仅限 GPU。

## 使用

在实验根目录运行，使用独立新目录。已有的输入及核验脚本保留在服务器。本例固定上面的权重和筛选清单，重训产物按实际 SHA 另做绑定。

```bash
export CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=4
py=~/nihaochen/envs/qwen21/bin/python
sd=/data/shangguanrz/pic-edit-experiments/姿态估计/four-skeleton-compair/.venv/bin/python
pilot=/data/shangguanrz/pic-edit-experiments/RL/group-semantic-reward-rl/gpu1-resume-20261215T0425Z
student=/data/shangguanrz/pic-edit-experiments/RL/group-semantic-reward-rl/gpu1-resume-20261215T0425Z/to-05/checkpoint-000003/pytorch_lora_weights.safetensors
sha=5afa497ccfaeb77a61223d444399cc6eddafb36e7e5198a80d21023716628540
teacher_sha=585cc9019657bb9775be4aa39b1b883a3eca18df2e37a791144ad388ac88d191
cd study-v6
export PYTHONPATH="$PWD"
"$py" scripts/train/train_semantic_feedback_rl.py hand-corrector \
  --dataset ../e1-data.jsonl --init-lora "$student" --init-sha "$sha" \
  --steps 4 --inference-steps 6 --output ../E1-new
"$py" experiments/semantic-feedback-flow-rl/scripts/sscd_study.py \
  --config configs/semantic_feedback_rl.yaml --student "$student" --student-sha "$sha" \
  --teacher-dir ../E1b --teacher-sha "$teacher_sha" --screened ../screened.json \
  --pilot "$pilot" --sdpose-python "$sd" --prior ../E23 --prior ../E23b --prior ../E23c \
  --diagnostic-usage ../paired-1/summary.json --output ../E23-new
```

第二条命令读取已核验的 E1b，使用 pilot 中受 SHA 约束的 agy 1.5.30 与现有网络预检。不要使用系统自动升级后的默认 agy 替代。
