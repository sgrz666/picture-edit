# 小红书双人 V9.1.1 FaceID SFT 与 RL

用同源双人 4Ref 训练双人身份绑定。Body、PoseLink 和 Interaction 从已提交的小红书双人 V7 S3 U3000 迁移，Contact Hand V3 采用 FoundHand 四轮权重。FaceID 从小红书单人验证选出的 U7000 迁入，在双人对上继续 SFT。Qwen-Image-2.1 固定使用原 SHA 和原 4Ref 缓存。

## 实验路径与验收

- 服务器实验根目录为 `/data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/native-v911-xiaohongshu-dual-sft-rl-20261208-v1`。训练、验证、测试固定为 1,074／101／25 对，按视频组隔离。SFT 和 RL 复用经过 SHA 校验的训练与验证条件。
- `initialization/` 保存 V7 与 Contact Hand → V8 → V9.1.1 的迁移记录，以及 FaceID 张量移植和逐张量读回记录。起点是 `native-v911-dual-faceid-warm.pt`，SHA256 `f27f356d27308391b04857634372aa0db1872e1909cbfb5795cb33cada857363`。其中 972 个张量来自双人迁移主干，100 个来自单人 U7000。U7000 是验证优选，单人独立测试的两套身份均值仍低于 FaceID OFF，因此双人验收保留两条配对基线。
- 双人 SFT 只更新 FaceID，预算 1,600 次更新，梯度累积 4，峰值学习率 `2e-5`。全图和逐人有效脸 ROI 使用 FM，每 4 次更新加入一次冻结身份识别器的对齐身份和双人对比监督。固定 25 个验证组、20 步 ODE、相同条件和 seed 对比 FaceID OFF、单人 FaceID 移植起点和双人 SFT。在 200、600、1000、1600 步验证，检查最差人身份、平均身份、绑定、串脸、人数、身体、Hands42 和 Source A 背景指标。
- 原定 SFT → RL 路线读取 `sft/approved.json`。用户随后指定直接 RL，实际运行见下节。

## 直接 RL

固定 25 组留出评测中，SFT U200 的平均身份分为 0.5240，最差人身份分为 0.5100，绑定分为 0.6769。移植起点对应分数为 0.5876、0.5648、0.7218。U200 未通过验收，冻结张量核对又触发了 CPU/CUDA 设备不一致，进程在保存权重前退出。图和评测 JSON 已保留在 `sft/validation/`。

`rl-direct-v1/` 以逐张量验收过的移植起点同时初始化 Policy 和冻结 Reference。显式使用 `--allow-init-sft`，保留初始化阶段记录。先检查数据和 SDE replay，随后计划 600 次 Guarded-GDPO 更新。每组 8 张、每批 2 组，每 25 次更新用同条件 ODE 对比起点，连续两次退化停止。使用 SDPose-Wholebody + YOLO11x、SCRFD + GlintR100 和 SpatialReward `face-hand`。接触标签覆盖为 0，记录不适用。独立 test 25 对用于比较起点与所选 RL 权重。

## 查看进度

修正版真实 GPU 小跑完成 5 次优化，5 次 FaceID 梯度均有限且非零。第 4 步两张脸都进入身份监督，梯度范数 0.333。记录在 `sft-smoke/output-v2/metrics.jsonl` 和 `sft-smoke/output-v2/preflight.json`。

```bash
RUN=/data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/native-v911-xiaohongshu-dual-sft-rl-20261208-v1
tail -f "$RUN/logs/pipeline-v2.log"
tail -n 8 "$RUN/sft/metrics.jsonl"
cat "$RUN/sft/approved.json"
cat "$RUN/rl-direct-v1/pipeline-state.json"
tail -f "$RUN/rl-direct-v1/logs/launcher.log"
```

RL 的数据与权重锁定记录在 `rl-direct-v1/data/pipeline-manifest.json`，逐段日志在 `rl-direct-v1/logs/`，更新数与早停原因在各段输出的 `summary.json`。原 SFT 的三组验证图和对应指标保留在 `sft/validation/`。

训练入口为 `scripts/train/train_qwen21_native_full_v911_dual_faceid.py`，本目录 `scripts/launch.sh` 按批准记录自动接入 RL。服务器 `source-v2/` 固定了本次运行的源码副本和文件 SHA。可在本地执行 `python -m pytest -q tests/test_native_v911_dual_faceid_sft.py` 核查逐人 ROI 权重和最差人身份门禁。历史身份审计曾发现训练和验证存在跨视频的相似人脸，结果按视频隔离口径解读。

## 2026-12-19　V9.1.1 U100 接入 Gemini 语义组评

用验证集第 1 对 `pair_089_698ede2e` 检查 Native Adapter 的采样结果能否进入 Gemini 语义 RL 的区域和全局优势计算。只采样一组，优化器更新 0 次。没有验证语义损失回传到 Adapter 或更新后的效果。

U100 在固定 25 对 ODE 上得 0.74966，通过门禁，高于 U125 的 0.74810，略低于移植起点的 0.74995。锁定 `rl-direct-v1/output/segment-002/update-000100-batch-000100.pt`，SHA256 为 `45150cf8abe5dccd324685c1e364b8a98c1dc6d8690e880abcc1468fa708b16b`。父链见上文直接 RL。沿用 Qwen、4Ref 条件和逐人 FaceID 缓存，576×768，10 步，SDE 索引 1，噪声 0.7，组种子 20261219。

[采样脚本](scripts/rollout_u100.py)保留原生奖励作诊断。[组评脚本](scripts/group_workspace_u100.py)从同一组 8 张图和 replay 读入，核对条件、概率和种子对应关系。它按原画布缩放源图，给 Gemini 看源图和合并骨架，用人物对应说明替换第三、四张图的引用。目标真人图不进入评审。目标关节使用 SDPose 的 134 槽位有效掩码，阈值 0.30。首轮盲评将 extra_hand 填入 body，未通过校验。复评在提示中列明校验器已有的区域限制，保留相同图片、编号和阈值。

Gemini Helium High 复评读取 18/18 张必读图，8/8 张均有严重结构缺陷，整体期望分为 0.05 至 0.85 分，满分 4 分。C07 排第一，全局优势 +1.656。三个激活区域中，左侧脸为 +1.333，右侧脸为 +1.071，右侧人物左手为 −0.654。另有两项手部漏检和两项身份漏检待复核。单组排名只能说明相对表现。

服务器实验根目录下的 `probe-20261219T0800Z/v3` 保存候选图、manifest 和 replay。`semantic3/group/judge_results/evaluation.md` 记录逐区评语，`semantic3/group/reward.json` 和 `semantic3/result.json` 分别保存区域与全局优势。原生分数未参与语义奖励。服务器 qwen21 环境通过 24 项 Native RL 和 30 项组评及人体结构测试。

在 sg 复跑时使用上面的 RUN 路径。以下第二步会对同一组候选调用 Gemini 或读取已验证缓存，使用前确认图片授权和调用预算。

```bash
cd "$RUN/probe-20261219T0800Z"
W=$PWD
P=~/nihaochen/envs/qwen21/bin/python
S=/data/shangguanrz/pic-edit-experiments/RL/group-semantic-reward-rl/pilot-helium16-20261219T0745Z
N=$(date -u +%Y%m%dT%H%M%SZ)
CUDA_VISIBLE_DEVICES=0,2 PYTHONPATH="$RUN/source-v2" "$P" -B rollout_v3.py "sample-$N" || exit 1
cd "$S/../gpu1-forty-20261219T033623Z"
CUDA_VISIBLE_DEVICES=2 PYTHONPATH="$S:$S/pilot:$W" "$P" -B "$W/semantic3.py" "$W/sample-$N" "$W/review-$N" "$S/configs/semantic_feedback_rl_group_reward.yaml"
```

## 40 步配对、一次语义 RL 更新与控制消融

实验在 sg 的 `$RUN/probe-20261219T0800Z/u100-forty-20261219T0855Z`。采样和消融均锁定上节 U100。先用 [paired_forty.py](scripts/paired_forty.py) 按 10 步原记录重放 8 个种子，在 [group_workspace_u100.py](scripts/group_workspace_u100.py) 中用同一版本的 Gemini Helium High 分组盲评。[compare_forty.py](scripts/compare_forty.py) 核对图片 SHA、权重、条件、评分配置和 seed，按 seed 配对。两次组评各核验 18/18 张图片。旧组未保存初始噪声摘要，跨步数只核对了 seed 和生成代码。SDE 索引 1 和噪声强度 0.7 不变，σ 从 0.931→0.855 变成 0.985→0.971。

| 验证组指标 | 10 步 | 40 步 |
|---|---:|---:|
| Gemini 整体期望分，满分 4 | 0.456 | 0.575 |
| 严重结构异常 | 8/8 | 7/8 |
| SDPose 检出两人 | 3/8 | 6/8 |
| 身份分 | 0.587 | 0.690 |
| 姿态分 | 0.873 | 0.832 |
| Gemini 手部归一化分，7 个共同可评种子 | 0.066 | 0.221 |

`comparison.json` 中 4 张提高、1 张持平、3 张下降。受益最大的是索引 03，整体分由 0.65 升至 1.85，但右侧人物的红衣变白。两个组只覆盖同一张源图和目标动作，评分来自两次独立组评。

### 一次更新

训练用独立样本 `pair_002_28_68f77f85`，验证图不参与梯度。40 步训练候选 8 张均通过人数和严重结构检查，7 个区域有有效奖励。3 条待复核记录都来自右侧人物牵手处的右手漏检，保留原评分和可见性记录。`require_visibility_review` 为 false。用 [semantic_update_once.py](scripts/semantic_update_once.py) 读取区域掩码和全局优势，执行结构及端点门禁。以 U100 为冻结参考，从存储的动作重算逐 token 概率，检验与记录的整图概率及可微回放的一致性。使用新 AdamW，Body、PoseLink、Interaction 学习率 5e-6，Hand、FaceID 为 1e-5。只执行一次 step。

最大逐 token 比率偏差 9.26e-5，低于 1e-4。梯度范数 0.001418，69 个可训练张量中 57 个改变，变化 L2 为 0.02211。700 个冻结张量通过校验。严格重建并回读 `step/last_checkpoint.pt`，SHA256 为 `7e888a36d92e8455331dadb327b917df22624043eb37f8a361ead3f57b352025`。这是单步 Adapter 快照，未保存可续训的优化器状态。

`step/lock.json` 保存门禁条件、历史迁移起点和 seed 42，`step/gate.json` 记录单对 20 步 ODE 结果。相较 U100，姿态 0.903→0.957，身份 0.708→0.703，手部 0→0。相较原始迁移起点，手部 0.044→0、最差人物手部 0.044→0、绑定 0.800→0.721，三项超出退化容限。未批准为默认权重，未做完整 25 对验收或独立 test。

### 为什么会变形

餐桌图中两个人都把夹着福字的手伸向镜头。SDPose 的 4 个腕点均未过有效性检查，按人、左右手排序，21 个手点中分别只有 0、6、9、0 个有效。4Ref 的源图和三张骨架图都从 1080×1440 等比缩放到 576×768。合并骨架在左上和右下留下零散指点，提示词没有说明夹福字和近镜头透视。原生手部评测只剩一只手的位置分，局部手势无资格。草地训练样本四只手共 84 个手点全部有效。两对还存在场景、遮挡和构图差异，不能用两组分差估算缺失手点的因果效应。

[历史核对脚本](scripts/historical_controls.py) 复查了 U65 的 15 对 × 2 个种子和 [U125 的 180 张分支实验](../../推理消融_v91/BRANCH_ABLATION.md)。U65 的 30 组全旁路都与原生基线像素一致。0.25、0.5、1 倍控制相对基线的 RGB 平均绝对差分别为 6.68、13.10、21.39，逐组单调增加。这项统计只衡量改动量。U125 普通双人组关 Global 后，6 对中 5 对背景 LPIPS 下降，4 对手势提高，5 对身份下降。平均变化分别为 −0.092、+0.093、−0.048。上述结果来自历史权重，与本轮分开解释。

[同图消融](scripts/diagnose_control.py) 取验证组索引 00 和 03，分别是首个种子和 40 步最高分种子。每个种子的 7 个配置核对初始噪声 SHA。除原组完整强度外，其余 12 张仅用 Native 诊断分和目视复核，没有交给 Gemini 重新排序。下表为 Source A 可靠背景区域的 L1，越小越好。

| 40 步设置 | 索引 00 | 索引 03 |
|---|---:|---:|
| 全旁路 | 0.04 | 0.05 |
| 全部增益减半 | 0.09 | 0.20 |
| 完整控制 | 0.22 | 0.20 |
| 只关 Global | 0.05 | 0.05 |
| 只开 Global | 0.16 | 0.19 |
| 全旁路 ODE | 0.03 | 0.05 |
| 完整控制 ODE | 0.17 | 0.22 |

两个种子中，只开 Global 就能复现大部分背景偏移，切成 ODE 也保留了这种差距。索引 00 的全旁路仍出现游离手，索引 03 的全旁路同时保留贴脸旧手和右下新手。关闭 Global 后，03 的红衣变成米色。全体增益减半对 00 有效，对 03 背景几乎无效。下一轮建议固定局部增益，单独扫 Global 的 0.25、0.5 和 1，并按腕点是否可见分组。当前证据尚不能区分 Body、PoseLink 和 Interaction 的单独作用。

### 复跑

在 sg 的 `$RUN/probe-20261219T0800Z` 使用上节的 W、S、P。从本目录 scripts 直传本次脚本，保留原来的 `v3`、`semantic3` 和两个源码快照。新目录名不得与旧结果重复。以下命令会调用 Gemini 组评，并在训练门禁通过后执行一次更新。复核已有结果时只读 `comparison.json`、`step/update.json`、`step/gate.json` 和两个 diagnosis 目录即可。

```bash
set -e
cd "$W"
D=u100-forty-$(date -u +%Y%m%dT%H%M%SZ)
export CUDA_VISIBLE_DEVICES=2 PYTHONPATH="$W:$RUN/source-v2" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
"$P" -B paired_forty.py "$D"
for part in val train; do
  (cd "$S/../gpu1-forty-20261219T033623Z"
   PYTHONPATH="$S:$S/pilot:$W" "$P" -B "$W/group_workspace_u100.py" "$W/$D/${part}40" "$W/$D/$part-gemini" "$W/semantic3/config.json")
done
"$P" -B compare_forty.py "$D"
export S
"$P" -B -c 'import os,sys,src.pose_control as pkg; pkg.__path__.append(os.environ["S"]+"/src/pose_control"); from semantic_update_once import main,Path; d=Path(sys.argv[1]).resolve(); main(d,d/"step")' "$D"
"$P" -B diagnose_control.py "$D"
"$P" -B historical_controls.py
```

本轮更新脚本在 sg 名为 `step40.py`，与仓库的 `semantic_update_once.py` SHA256 相同。消融切卡前完成的两项在 `diagnosis/`，其余在 `diagnosis2/`。全新复跑会直接写入 `diagnosis2/`。旧实验汇总依赖服务器的 `推理消融` 目录。

## 2026-12-19　拆分 Global 的 40 步推理消融

本轮检查 Body、PoseLink 和 Interaction 对背景、服饰和动作的影响。沿用上节 U100，SHA256 为 `45150cf8abe5dccd324685c1e364b8a98c1dc6d8690e880abcc1468fa708b16b`。未加载上节的单步更新。全程不训练，采用原 4Ref 缓存、seed 42、40 步确定性 ODE、576×768。每组核对初始噪声、条件文件和图片 SHA。原生对照在已安装 Adapter 的推理流程中关闭所有注入。

[先看草地牵手和草地展开](output/split-global-20261219T1100Z/index.html)。草地牵手取自原训练集，其余四组来自验证集。牵手、展开、并肩交叠三组每人 Body17 和 Hands42 全部有效。比心组两人各 15/17 个身体点，手点齐全。餐桌组两人分别有 7 和 10 个身体点，四腕均不可用，手点共 15/84。餐桌的局部手势不参与均值，手部总分只含一只手的位置。SDPose 使用 geometry134、0.30 置信度门和画布边界检查。

[split_global.py](scripts/split_global.py) 在每次残差写回前独立乘系数，避免共用 pose_gain 同时改变 Body 和 PoseLink。扫描某一支时其余两支为 0，Hand 为 0.25，FaceID 为 1。三支共用一个 0 倍基线。另测全旁路、三支全开，以及保留 PoseLink 和 Interaction 的两组反向验证。每个场景 14 张，共 70 张。没有遍历 64 种三支组合。每张非旁路图记录 Body 1280 次、PoseLink 和 Interaction 各 240 次写入位置，检查缩放前后的 RMS，计数包括零写入。

| 配置 | 背景 L1 ↓ | DINOv2 外观 ↑ | 姿态 ↑ | 身份 ↑ | 局部手势 ↑ |
|---|---:|---:|---:|---:|---:|
| 全旁路 | 0.0271 | 0.7754 | 0.9876 | 0.6425 | 0.6135 |
| 三支归零，保留 Hand、FaceID | 0.0276 | 0.7740 | 0.9876 | 0.6118 | 0.5824 |
| Body 0.25 | 0.0304 | 0.7728 | 0.9899 | 0.6369 | 0.5525 |
| Body 0.5 | 0.0547 | 0.8022 | 0.9868 | 0.6400 | 0.4844 |
| Body 1 | 0.0978 | 0.8030 | 0.9839 | 0.6553 | 0.4577 |
| PoseLink 1 | 0.0294 | 0.7819 | 0.9870 | 0.6275 | 0.5689 |
| Interaction 1 | 0.0285 | 0.7743 | 0.9862 | 0.5961 | 0.5491 |
| 三支全开 | 0.1130 | 0.7940 | 0.9847 | 0.6497 | 0.4791 |
| 仅关 Body | 0.0306 | 0.7815 | 0.9861 | 0.6162 | 0.5790 |
| 仅降 Body 至 0.25 | 0.0378 | 0.7989 | 0.9860 | 0.6451 | 0.5133 |

**背景变化主要来自 Body。** 在每个场景中，Body 1 的 Source A 可靠区域背景误差都高于另外两支单开。三组完整骨架的平均背景误差从三支归零的 0.024 升到 Body 1 的 0.085。餐桌组 Body 1 为 0.121，三支全开为 0.190，组合后还有额外偏移。未单独测试所有两两组合，不能把额外偏移归给某一支。

**直接关 Body 会丢失服饰信息。** 草地展开图的两件外套在只关 Body 时变成短袖。保留另外两支、Body 取 0.25 后，蓝绿色外套恢复，背景 L1 为 0.018，低于全开的 0.055。并肩交叠图中，关 Body 还会留下源图横伸的裤腿。比心图是反例，Body 0.25 把左侧黑外套改成了粉色。DINOv2 衡量人物外观相似度，受裁剪、遮挡和人物匹配影响，不能代替逐图验衣。

Interaction 单开从 0 到 1 时，平均绑定分由 0.795 降至 0.646，牵手图由 0.883 降到 0.426。五组都缺少正接触标签，本轮无法判断接触准确率。PoseLink 单开 0.5 的局部手势为 0.588，接近三支归零时的 0.582。没有证据支持全局关闭两条分支。建议优先复测 Body 0.25、PoseLink 1、Interaction 1，并在更多种子上单独检查交互身份与服饰。未改默认配置。

### 产物和复跑

服务器目录为 `$RUN/probe-20261219T0800Z/split-global-20261219T1100Z`。a、b 为主扫描，c 为反向验证，d 为补充的比心组。首轮 run 在评分器路径校验处停止，未出图。后续核对两份评分代码的相同 SHA，将路径映射到消融快照，模型路径与 SHA 不变。[split_appearance.py](scripts/split_appearance.py) 沿用历史分支实验的 DINOv2 权重锁，按图像 SHA 复评。两次姿态分最大绝对差小于 0.000079。未调用 Gemini。

在 sg 复用上节 W 和 P，先把本目录的 split_*.py 以及 paired_forty.py、rollout_u100.py 直传到 W。使用空闲卡，按以下顺序可串行复跑。最后两条命令也可在本地对 a、b、c、d、appearance 的副本执行。新建输出目录，保留上一轮结果。

```bash
set -e
cd "$W"
export PYTHONPATH="$W/../../../../推理消融/adapter推理消融/source:$W" CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
N=split-global-$(date -u +%Y%m%dT%H%M%SZ)
"$P" -B split_preview.py "$N"
"$P" -B split_global.py "$N/a" grass table
"$P" -B split_global.py "$N/b" open overlap
"$P" -B split_confirm.py "$N/c" grass open table overlap
"$P" -B split_extra.py "$N/d"
"$P" -B split_appearance.py "$N"
"$P" -B split_review.py "$N" a b d
"$P" -B split_board.py "$N"
```

[逐图结果](output/split-global-20261219T1100Z/results.csv)和[汇总](output/split-global-20261219T1100Z/summary.json)由本地脚本生成，原图和评测文件保留在服务器及本机，未纳入源码提交。

## 双人脸部排查 · 2026-12-19

[逐人对照页](output/face-audit-20261219T1243Z/index.html)可切换场景、人物和配置，点击脸部查看未经增强的整图。沿用上一节 U100、4Ref、576×768 和 40 步 ODE。原来 70 张图的 GlintR100 数据来自已有评测。新跑 35 张，另做 10 张 VAE 解码。训练集 1 对、验证集 4 对，都是上节样本。未更新权重或默认配置。

### 逐脸结果

三条 Global 分支均为 1。默认 Hand 为 0.25，FaceID 为 1，在最终写回处调整倍数。seed 42 的两列身份分是生成脸对源脸的原始余弦。NME 是生成脸和目标脸的 SCRFD 五点平均距离除以目标脸框对角线，越小越接近目标位置。它不评价眼睛和牙齿的自然度。

| seed 42，每行 10 张脸 | GlintR100 | w600k | 五点 NME |
|---|---:|---:|---:|
| 上轮全旁路 | 0.3064 | 0.2985 | 0.0242 |
| 上轮全开 | 0.3082 | 0.3045 | 0.0193 |
| 本轮全开 | 0.3089 | 0.3054 | 0.0193 |
| FaceID 0.5 | 0.3914 | 0.3681 | 0.0238 |
| 仅关 FaceID | 0.4411 | 0.4210 | 0.0324 |
| 仅关 Hand | 0.3178 | 0.3096 | 0.0193 |
| 关闭 Hand 和 FaceID | 0.4475 | 0.4219 | 0.0325 |

相对本轮全开，关 FaceID 后 Glint 10/10 提高，w600k 9/10 提高，五点误差 9/10 增大。仅看 4 对验证样本，Glint 从 0.3193 升至 0.4528，w600k 从 0.3072 升至 0.4184。全开和全旁路的均值接近，逐人变化却不同。并肩图第二人从全旁路 0.155 到全开 0.196，再到关 FaceID 0.536。比心图第二人在半强度下得 0.306，高于全开 0.250 和关闭 0.252。

seed 43 复核全开与仅关 FaceID。关掉后 Glint 共同可评的 8 张脸中 7 张提高，平均配对差 +0.0963。展开图全开、餐桌图关 FaceID 时第二人各漏匹配一次，保留缺失记录。独立 w600k 使用目标位置与 SCRFD 一对一配对，10/10 提高，均值 0.3333→0.4513。五点误差 0.0234→0.0317。两种识别器共用 SCRFD，Glint 还参与了模型条件编码。未做人类盲评或 Gemini 评分。

### 判断边界

10 张源脸全部命中有效缓存，每组两人的 FaceID 区域无重叠。小脸宽度可低至约 31 px。草地展开图的目标框内仅有 4 和 3 个有效 token 中心。源图与真实目标图身份余弦均值 0.800，源图 VAE 重建对原图均值 0.842，均明显高于生成结果。即使全旁路也有身份漂移。缓存未失效、人物顺序未反转，仍需区分姿态变化、遮挡和小脸自身的识别误差。

FaceID 在 8 层、40 步中逐人写入，当前配置未启用 per-person RMS 上限。seed 43 按人对 320 次写入取均值，脸区增量 RMS 与注意力输入 Hidden RMS 之比为 2.81–4.08。两者属于不同位置的张量，不能据此推断整个 Block 输出放大了多少。seed 42 的 first_hand_face_overlap 只计 Hand 位置和全目标序列的索引交集，不能解释为脸手掩码重叠。强度扫描支持 FaceID 写入过强或内容不匹配的解释，未区分具体层、时段和训练目标。建议先用 0.5 作折中候选，再做留出复核。与[单人 U7000 的独立测试](../../native-v911-single-faceid-xhs-10k/README.md)观察到的定位与身份取舍一致。

### 查看和复跑

服务器目录为 `$W/face-audit-20261219T1243Z`，W、P 沿用上节。先将本节 face_*.py 以及上节依赖脚本传至 W。a、b 记录 seed 42，confirm 为 seed 43，inputs 是只读缓存核查，vae-check 只用锁定缓存解码，landmarks 为独立复评。源脸和目标照片的五点仅用于离线核对。已有的 second 为早期复评，最终用 landmarks。服务器 vae_v2.py、landmarks.py 分别与本地 face_vae_check.py、face_second.py 的 SHA 一致。

```bash
set -e
cd "$W"
export PYTHONPATH="$W/../../../../推理消融/adapter推理消融/source:$W" CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
N=split-global-20261219T1100Z
F=face-audit-$(date -u +%Y%m%dT%H%M%SZ)
mkdir "$F"
"$P" -B face_inputs.py "$N" "$F/inputs"
"$P" -B face_sweep.py "$F/a" grass table heart
"$P" -B face_sweep.py "$F/b" overlap open
"$P" -B face_recheck.py "$F/confirm"
"$P" -B face_vae_check.py "$N" "$F"
"$P" -B face_second.py "$N" "$F"
"$P" -B face_review.py "$N" "$F"
"$P" -B face_summary.py "$F"
"$P" -B face_board.py "$N" "$F"
```

[逐人 CSV](output/face-audit-20261219T1243Z/people.csv)包含 seed 42 共 190 条，另见[第二个种子与汇总](output/face-audit-20261219T1243Z/summary.json)。本地对照页依赖同级的上一轮输出目录。图片和含人脸的记录未提交到 Git。

## Mayradai Quality 和 ID LoRA 对照

[交互对照页](output/mayradai-20261219T1346Z/index.html)可按场景切换源图、目标骨架、6 张整图与两行同尺度脸部裁剪，自由对比默认预选 `F (both-f0)` 与 `D (plain-f0)`。沿用上节 5 组输入（训练 1 对 `grass`，验证 4 对 `table`、`heart`、`overlap`、`open`）、U100（SHA256 `45150cf8...`）、4Ref 提示、576×768、40 步 ODE 与 seed 42。两份外部 LoRA 仅在前向动态挂接 Transformer 176 处线性投影（逐图撤下并核对冻结参数版本号），原生 Hand 保持 0.25，Body/PoseLink/Interaction 为 1。

全部 30 张图、30 份采样记录与 30 份独立 `w600k_r50` 评分通过 [mayradai_verify.py](scripts/mayradai_verify.py) 验收（`Verified 30 renders and 60 face slots`），服务器与本地副本目录均为 `mayradai-20261219T1346Z`（验收目录 `verified-20261219T145906Z`）。核对全部 30 份写入统计：`f0` 下 15/15 原生 FaceID 实际写入 RMS 为 `0.0000`；`f1` 下 15/15 与原始增量一致（`actual/hidden` 为 `0.381–0.868`）。两份无 LoRA 基线（`plain-f1` 对 `repeat`、`plain-f0` 对 `face-off`）因浮点非确定性未逐比特重合，10 图中 9 张像素 MAE 为 `0.34–1.39/255`（`table plain-f1` 为 `5.45/255`），Glint/w600k 复跑漂移在 `±0.027` 内，背景 L1 漂移 `≤ 0.0023`，远小于本轮效应量。

### 验证集 4 对汇总（图级指标按图去重，手部仅计 3 组有效场景 `heart/overlap/open`）

| 配置（Q / ID / 原生 FaceID） | Glint (n) ↑ | w600k (n) ↑ | 五点 NME ↓ | Sharp | Pose ↑ | 有效 Hands ↑ | 局部手势 ↑ | 双人检出 | Source A BG L1 ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A `plain-f1` (0 / 0 / 1) | 0.3157 (8) | 0.3022 (8) | 0.0183 | 106.5 | 0.9702 | 0.6778 | 0.4335 | 4/4 | 0.1114 |
| B `quality-f1` (1 / 0 / 1) | 0.2999 (7) | 0.3004 (8) | 0.0191 | 68.4 | 0.9269 | 0.6632 | 0.3992 | 3/4 | 0.1007 |
| C `both-f1` (1 / 0.6 / 1) | 0.3693 (8) | 0.3816 (8) | 0.0190 | 118.8 | 0.9717 | 0.6803 | 0.4350 | 3/4 | 0.1048 |
| D `plain-f0` (0 / 0 / 0) | 0.4322 (7) | 0.4189 (8) | 0.0306 | 123.1 | 0.9745 | 0.6693 | 0.4240 | 3/4 | 0.0887 |
| E `quality-f0` (1 / 0 / 0) | 0.4644 (8) | 0.4477 (8) | 0.0294 | 73.9 | 0.9574 | 0.6524 | 0.3829 | 4/4 | 0.0732 |
| **F `both-f0` (1 / 0.6 / 0)** | **0.5402 (7)** | **0.5197 (8)** | **0.0254** | 123.5 | **0.9799** | **0.6990** | **0.4701** | 3/4 | **0.0589** |

配对统计（`验证集 4 对` / `全部 5 对`）：

- **F − D（关原生 FaceID 下双 LoRA 净增益）**：Glint 均值 `+0.0784`（中位 `+0.0803`，`5/6` 升；全 5 对 `+0.0945`，`7/8` 升），独立 w600k 均值 `+0.1009`（中位 `+0.1011`，`7/8` 升；全 5 对 `+0.1157`，`9/10` 升），五点 NME 改善 `−0.0052`（`7/8` 降；全 5 对 `−0.0032`，`8/10` 降），Pose `+0.0054`，有效 Hands `+0.0297`（手势 `+0.0461`），Source A BG L1 下降 `−0.0299`（`0.0887 → 0.0589`）。
- **单加 Quality（B − A / E − D）不可单用**：两支均导致清晰度骤降约 35%–40%（`0/10` 升高）、目视呈蜡质磨皮感，且姿态与手势同步回落（验证集 Pose `−0.0433` / `−0.0171`，有效 Hands `−0.0146` / `−0.0168`）。`f1` 下验证集身份无正向收益（Glint `−0.0085`，w600k `−0.0018`），还诱发 `grass B` 肩部幻觉小头（`det=3`）与中心牵手错乱，以及 `table B` 人物 1 发色变金、白猫帽变红且 `w600k` 跨人相似度（`0.406`）反超本人（`0.288`）。
- **叠加 ID 0.6（C − B / F − E）挽回质量并推高身份**：验证集 `F − E` 使 Glint `+0.0719`（`6/7`）、w600k `+0.0720`（`6/8`）、NME `−0.0040`（`6/8`）、Pose `+0.0225`、有效 Hands `+0.0466`、BG L1 `−0.0143`；同时消除单 Quality 的磨皮、背景漂移与 `grass B` 幻觉小头。
- **F 对比原生 FaceID 组（F − A / F − C）**：验证集 `F` 相对 `A (plain-f1)` 在 Glint 提高 `+0.2362`（`7/7`）、w600k 提高 `+0.2175`（`8/8`），Pose（`+0.0097`）、有效 Hands（`+0.0212`）均占优，Source A BG L1 近乎减半（`0.1114 → 0.0589`）；相对 `C (both-f1)` 仍高出 Glint `+0.1436`（`7/7`）和 w600k `+0.1381`（`8/8`），说明当前原生 FaceID 与外部 ID LoRA 存在明显拮抗。唯一未追平的量化项是五点 NME（`F` 为 `0.0254`，仍高于 `A` 的 `0.0183`，但已收回 `D` 相对 `A` 一半以上的定位偏移）。

### 异常、目视结论与建议

- **全部 6 处自动告警均已目视定位**：(1) `table` 的 `B/C/D/F` 均触发 `det=3`，根因是 `table` 条件骨架左上角残留 3 个零散关键点，模型在红蝴蝶结上方绘出微型第三人（`C/F` 尤为清晰）；(2) `open F` 人物 2 出现 Glint 漏检，目视五官完整且优于 `D/E`，属帽檐阴影下小脸检测波动（`w600k=0.510`，`det_conf=0.851`）；(3) `table D` 人物 1、`table B` 人物 2 各出现一次 Glint 漏检，其中 `table B` 同时伴随前述跨人漂移与红帽/金发变异；(4) `grass B` 的 `det=3` 来自人物 1 右肩上方幻觉出的微型人物 2 头像。
- **逐场景目视**：5/5 场景均以 **F (`both-f0`)** 综合最佳（修正了 `table D` 人物 2 伸舌口型与 `heart D` 人物 2 帽下眼部糊黑，`overlap`/`grass`/`open` 身份与背景均最贴源图）。共有弱点：`overlap` 全部 6 组及 `open` 除 `D` 留微弱镜框外均丢失人物 1 细框眼镜（`heart` 粗框眼镜在 `F` 中最清晰）。
- **结论与下一步**：在当前 5 组 seed 42 评测中，**关闭原生 FaceID + 外部双 LoRA (`F: Quality 1 + ID 0.6`)** 在两套独立识别器方向高度一致，目视未见新增严重副作用，且不牺牲姿态、手部与背景保持；单开 Quality 不可取。因本轮仅单种子 4 对验证集，**暂不更新默认权重或生产配置**。建议按[交接单](MAYRADAI_HANDOFF.md)追加 seed 43 对照（`F` vs `D` 共 10 张），并视需要补测 `f0` 下单 `ID 0.6`（排除 Quality 依赖）与 `ID 0.4` 强度，随后在 25 对完整验证集上复核。

本地审计与对照页复现（原图、权重与含人脸结果保留在服务器与本机，未提交至 Git）：

```bash
python scripts/mayradai_audit.py output/mayradai-20261219T1346Z output/face-audit-20261219T1243Z output/mayradai-20261219T1346Z/verified-20261219T145906Z
PYTHONPATH=scripts python scripts/mayradai_board.py output/split-global-20261219T1100Z output/face-audit-20261219T1243Z output/mayradai-20261219T1346Z
```

## 人脸身份与目标姿态联合复核

在本目录运行 `python -B scripts/compare_identity_pose.py`，只读上述三轮存档，排除训练样本草地牵手。验证集 4 对中，F 相对 D 有 7/8 张脸同时提高 w600k 且五点 NME 不增。F 与全旁路比较时有 3/8 张脸满足同一条件。详见[逐人指标、论文调研与下一轮对照设计](../../../docs/Qwen21_FaceID_调研与验证_20261219.md)。

## 干净轨迹查询消融（待跑）

[实验计划与复跑命令](scripts/hidden_plan.md)沿用 U100 的五组场景。先重放全旁路和全开，复用弱 Body 对照，再用五种查询替换检查残差幅度和干预时段。首次加载期间已停止，尚无 D 组结果。
