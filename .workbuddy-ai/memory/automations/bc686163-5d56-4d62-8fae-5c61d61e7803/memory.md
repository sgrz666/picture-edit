# 双人 V9.1.1 FaceID RL 巡检记录

实验根：`/data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/native-v911-xiaohongshu-dual-sft-rl-20261208-v1/rl-direct-v1`
初始化：`initialization/native-v911-dual-faceid-warm.pt`（f27f356d…，--allow-init-sft）

## 巡检基线（供后续对比）
- check-data 阶段无逐文件进度输出，`data/check-data.json` 仅在阶段结束时写入（0 字节=进行中），**日志长时间静默属正常**，不要误判卡死。
- check-data 子进程会占用 30+ 核（pcpu 3000%+），节点 load 会到 60~120，属正常。
- 判定活跃的可靠依据：`/proc/<PID>/io` 的 read_bytes 增长 + 进程 state=R。
- `logs/check-data.log` 开头含一行巨大 JSON（lineage 继承清单），grep 前需 `awk 'length($0)<400'` 过滤，否则输出爆炸。
- 日志时间戳为服务器本地时间（UTC+8），当前会话时钟为 EST，比较 mtime 时注意时区差 13 小时。

## 执行历史
### 2026-12-08 20:01 (UTC+8) / 07:00 EST
- 结果：正常。phase=check_data_running，train 未开始，update 0/600。
- 主 2531125 / 子 2532423 均存活，elapsed 1h37m；子进程 state=R，pcpu 3549%。
- read_bytes 33.52→33.59 GB（18s 增 72 MB），确认在推进。
- 无 Traceback/OOM/NCCL/min-free 告警。磁盘可用 9.9 TiB。load 67.9/74.3/122.7。
- 下一步关注：check-data 何时结束、preflight 是否通过、train 首段启动。

### 2026-12-08 21:09 (UTC+8) / 08:07 EST（用户追问）
- 结果：正常。check-data 于 ~20:44 通过（总耗时约 2h21m，18:23→20:44），preflight 通过（1 batch / 2 图 / max_ratio_error 0.0），phase=training。
- 主 2531125（2h44m）+ 新子进程 3228888 `train`（24m，state=R，111% CPU，10 线程），正在加载 xiaohongshu body.npz 预热，read_bytes +152 MiB/25s。
- output/ 下仅有 preflight，segment-001 目录与 metrics.jsonl 尚未生成，logs/segment-001.log 只有 LAUNCH 头 → train 启动预热中，update 仍 0/600。
- preflight SFT baseline（2 图固定 ODE）：identity 0.7227 / binding 0.7881 / background 0.0185 / hands 0.0441 / layout 0.6807 —— 后续 25 步验证的对照起点。
- check-data 结论：data_signature 1527bfa9…，pose_backend=sdpose，无错。
- 下一步关注：segment-001 何时出首条 metrics、update 25 的首次验证四项指标。

### 2026-12-08 21:21 (UTC+8) / 08:18 EST
- 结果：正常但预加载偏慢。phase=training / segment-001，update 仍 0/600，`output/segment-001/` 与 metrics.jsonl 尚未生成，`logs/segment-001.log` 仅 LAUNCH 头。
- 主 2531125 存活 2h58m；子 3228888（train）35m，state=D（disk sleep，wchan=folio_wait_bit_common），10 线程。
- 推进证据：fd3 依次 shard-0 supervision.npz → shard-0 references.npz → shard-4 references.npz；read_bytes 12.36→12.59 GB（约 2.5 MB/s），确认非卡死。
- 慢因：节点 load 586/512/270，他人在跑（另一 python 437% CPU、dongyw rsync）。磁盘 9.8 TiB 可用，无 Traceback/OOM/NCCL/min-free 告警。
- 新基线：train 启动后需逐帧读 references.npz 预热，1074 个任务在磁盘争抢下可能耗时 >30 分钟；state=D 属正常现象，勿据此判异常。
- 下一步关注：segment-001 首条 metrics、update 25 首次验证四项指标。

### 2026-12-08 22:20 (UTC+8) / 09:17 EST（用户追问进展）
- 结果：仍在跑，但 1h36m 内 update 仍 0/600。子进程 3228888 已从预热转入 rollout：567 线程、~3900% CPU（15s 内 utime +58700 ticks）、wchan=0，逐任务读 body.npz（shard-0→4→3），read_bytes 29.37→29.44 GB。
- 日志 21:44 后无新行（末行为 SpatialReward 权重加载 100%），`output/segment-001/` 仍未创建 —— 首条 metrics 要等 update 1 完整跑完（2×8 rollout + reward）。
- 节点 load 已从 586 回落到 52/56/67，磁盘 9.5 TiB，无错误关键字。
- 关注点：单 update 耗时尚未知，若 30 分钟后仍无 update 1，需查单图生成耗时（GPU 争抢）。

### 2026-12-08 22:18 (UTC+8) / 09:18 EST
- 结果：正常但仍在预热。phase=training / segment-001，update 0/600，`output/segment-001/` 仍不存在，日志末行 21:44（已静默 34 分钟）。
- 主 2531125（3h55m）+ 子 3228888（train，1h33m，pcpu 1723%）均存活；子 state=D，wchan=folio_wait_bit_common。
- read_bytes 29.44→29.53 GB / 30s（约 3 MB/s）；fd3 已推进到 shard-7 body.npz（08:18 时为 shard-4）→ 确认在逐帧预热，非卡死。
- 无 Traceback/OOM/NCCL/min-free 告警；磁盘 9.5 TiB 可用；load 58.2/58.4/68.2（较 21:21 的 586 大幅回落）。
- 新基线：预热阶段会逐个 shard 顺序读 body.npz，日志可静默 30-60 分钟，以 fd 推进 + read_bytes 增长为唯一活跃判据。
- 下一步关注：segment-001 目录出现时机、首条 metrics、update 25 首次验证。

### 2026-12-08 23:22 (UTC+8) / 10:19 EST
- 结果：正常。phase=training / segment-001，update 0/600，metrics.jsonl 尚未生成。
- 主 2531125（4h56m）+ 子 3228888（train，2h35m）存活；子 state=R，2514% CPU，1129 线程。
- segment-001 于 23:04 创建，run.json 23:12 写出（7.4 MB）；随后进入段内 SFT 基线固定 ODE 验证 `ode-sft/`，23:13 起逐张出图（约 55s/张），23:22 已 10/25 张，预计 ~23:36 完成后进入 update 1 rollout。
- **新基线**：`ode-sft` 是段首 SFT 基线验证（cli.py:1104 `_evaluate(..., output/'ode-sft')`，每 val key 一张图，共 25 张），非训练本身；此阶段 read_bytes 可零增长（纯 GPU 推理），应以 ode-sft PNG 新增 + write_bytes 增长判活，不要用 read_bytes。
- 无 Traceback/OOM/NCCL/min-free 告警；磁盘 9.0 TiB 可用；load 21.2/17.6/33.4。
- 下一步关注：ode-sft 25 张出齐 + ode-sft.json 写出、update 1 首条 metrics、update 25 首次验证四项指标。

### 2026-12-09 00:01 (UTC+8) / 2026-12-08 11:01 EST
- 结果：正常，进入正式训练。phase=training / segment-001，**update 2/600**（日志末两条 `optimizer_updates: 1/2, generated_images 16/32`），rollout-000003 进行中。
- 主 2531125（5h37m）+ 子 3228888（train，3h16m，2104% CPU，state=R，RSS 12.1 GB）存活。
- ode-sft 段首基线 25 张于 23:35 完成并写出 ode-sft.json：identity 0.6256 / worst_person_identity 0.5968 / binding 0.8004 / worst_person_binding 0.7949 / pose 0.9730 / hands 0.6452 / layout 0.9657。
- **新基线**：本训练没有 metrics.jsonl，逐更新进度只写在 `logs/segment-001.log` 的 JSON 行（`optimizer_updates`/`generated_images`/`status=updated`）；每 update = 2 个 rollout-xxxxxx 目录（16 张），约 10 分钟。checkpoint 尚未产生（save-every 5），首个 ckpt 在 update 5。
- 磁盘 8.7 TiB 可用；load 15.8/16.7/21.0；read_bytes 123447.7→123448.6 MB / 20s（生成阶段读盘很少，仍增长即非卡死）；无 Traceback/OOM/NCCL/min-free。
- 按 10 分钟/update 估算 600 步约需 4 天；下一步关注 update 5 首个 checkpoint 与 update 25 首次验证四项指标。

### 2026-12-09 00:25 (UTC+8) / 2026-12-08 11:25 EST（用户要求：单样本 RL 过程反馈 Word）
- 产物：`reports/双人V911_FaceID_RL_单样本更新过程反馈_20261208.docx`（11 页：封面+目录+9 页正文，3 图 5 表）。
- 选样：`output/segment-001/rollout-000001` 第 0 组 `pair_118_31_6a5484fa`（384×480，8 张）。advantage +1.385(#6) ~ −1.492(#5)。
- 关键复算：advantage = 逐项组内白化 × 有效权重 → 加权求和 → 再标准化到 std≈1（复算与记录同号同序，残差来自逐候选适用性掩码）。
- 关键发现：16 个人脸区域只有 1 个通过可评估性检查，spatial_face 压在 0.0–0.22；spatial_hand 八张全 0 → 有效权重 0；identity 组内 std 仅 0.036（权重 0.205 却几乎不区分）；胜负由 hands(极差0.242)/binding(0.432) 决定。update 1：KL 7.9e-8、clip 0、相对位移 3.4e-4~1.1e-3。
- 复用要点：本训练无 metrics.jsonl；rollout 目录内 `rollout.json` 含逐候选 reward/advantage/逐人 identity，`replay.json` 含梯度/KL/参数位移。拼接图脚本在 `.workbuddy-ai/tmp/rl-case/mkfig.py`。
- 文档生成走 workbuddy-docx full_pipeline：`<style> :root` 必须写**字面值**，写 `var(--typography-*)` 会因 token 未注入而全部回退默认字号（本次踩坑，已修正为 20/15/12pt 等）。

### 2026-12-09 00:55 (UTC+8) / 2026-12-08 11:55 EST（用户要求整理前几次 update 生图）
- 产物：`reports/rl-rollouts-20261208/`（README.md + 00-总览-112张.png + update-01..07.png）。覆盖 update 1—7、14 组、112 张；update 8 生成中未收录。
- 结构：**1 个 rollout 目录 = 1 次 update = 2 组 × 8 张**（此前误以为 2 个目录/update，已纠正）。
- 关键发现：`pair_031_6a69cd0b` 在 update 3 与 update 7 各被采样一次，identity 0.830→0.821、binding 0.834→0.885、hands 0.197→0.188，四次更新几乎无变化，与 KL 1e-8 一致。
- hands 低分组（pair_118 0.171 / pair_034 0.172 / pair_031 0.197）都是贴脸自拍、手被脸遮挡；pair_277 0.701、pair_160 0.632 正常。
- 部分视频帧组 identity/binding 整组"不适用"（update 3 g0、update 2 g0 binding），只在 pose/hands/layout 上产生梯度。
- 脚本：`.workbuddy-ai/tmp/rl-case/mkrollouts.py`（每 update 明细）、`mkoverview.py`（112 张总览）。

### 2026-12-09 01:01 (UTC+8) / 2026-12-08 12:00 EST
- 结果：正常。phase=training / segment-001，**update 8/600**，第 9 次 rollout 进行中。
- 主 2531125（6h37m）+ 子 3228888（train，4h16m，1731% CPU，state=R，RSS 17.7 GB）存活。
- 首个 checkpoint：`output/segment-001/update-000005-batch-000005.pt`（1.7 GB，00:25）。
- 速率稳定约 10 分钟/update；read_bytes 124.15 GB（20s +69 KB，生成阶段读盘少属正常），write_bytes 同增。
- 磁盘 8.1 TiB 可用；load 20.4/25.1/23.9；无 Traceback/OOM/NCCL/min-free。
- 待办：update 25 首次验证（对照 ode-sft 基线 identity 0.6256 / worst 0.5968 / binding 0.8004 / pose 0.9730）。

### 2026-12-09 09:36 (UTC+8) / 2026-12-08 20:34 EST
- 结果：正常。phase=training / segment-001，**update 55/600**，rollout-000056 出图 14/16。
- 主 2531125（15h12m）+ 子 3228888（train，12h50m，911% CPU，state=R，RSS 61 GB）存活。
- 两次验证已完成：ode-000025 identity 0.6234 / worst 0.5933 / binding 0.8003 / pose 0.9729，`regressed=True` 但仅命中 two_person_detection_rate、person_count_error 两个辅助项；ode-000050 identity 0.6244 / worst 0.5949 / binding 0.7974 / pose 0.9742，`regressed=False` → patience 已归零，未早停。
- 核心四项相对 ode-sft 基线（0.6256/0.5968/0.8004/0.9730）基本持平，55 步内无明显提升（KL 极小所致）。
- read_bytes 134.75→134.77 GB / 20s；最新 ckpt update-000055；无 Traceback/OOM/NCCL/min-free。
- **磁盘新基线**：/data 可用从 8 小时前 8.1 TiB 骤降到 3.6 TiB（22T/19T used），非本训练写（本训练 write_bytes 仅 20 GB），系他人在写；仍远超 50 GiB 门槛，但需持续关注。

### 2026-12-09 10:06 (UTC+8) / 2026-12-08 21:05 EST
- 结果：正常。phase=training / segment-001，**update 59/600**，rollout-000060 进行中。
- 主 2531125（15h42m）+ 子 3228888（train，13h20m，899% CPU，state=R，RSS 61.5 GB）存活。
- 速率约 7.3 分钟/update（29 分钟内推进 4 步），按此 600 步约需 2.7 天。最新 ckpt update-000055（09:30，1.66 GB）。
- 两次验证：ode-000025 regressed=True（仅 two_person_detection_rate / person_count_error 辅助项）；ode-000050 regressed=False → patience 归零，未早停。四项基本持平 ode-sft 基线（0.6256/0.5968/0.8004/0.9730），identity 0.6244、binding 0.7974 略降。
- read_bytes 134.77→135.67 GB（30 分钟 +0.9 GB）；磁盘 3.2 TiB 可用（较 09:36 的 3.6 TiB 再降 0.4 TiB，仍远超门槛）；load 11.6/18.2/20.9；无 Traceback/OOM/NCCL/min-free。
- 待办：update 75 第三次验证（决定是否早停）。

### 2026-12-09 11:02 (UTC+8) / 2026-12-08 22:00 EST
- 结果：正常。phase=training / segment-001，**update 64/600**（日志末行 optimizer_updates 64，generated_images 1024），rollout-000065 出图 8/16。
- 主 2531125（16h38m）+ 子 3228888（train，14h17m，872% CPU，RSS 65.7 GB）存活；子 state=S / wchan=futex_do_wait（主线程等 worker 线程，正常）。
- read_bytes 137425→137453 MB / 20s（+27 MB），确认在推进。最新 ckpt update-000060（10:15，1.66 GB）；05:55 区间 59→64 步 = 约 11 分钟/update。
- 磁盘 2.7 TiB 可用（较 10:06 的 3.2 TiB 继续下降，仍远超 50 GiB）；load 22.4/19.0/19.0；无 Traceback/OOM/NCCL/SDE/min-free。
- 待办：update 75 第三次验证（决定早停）；按 11 分钟/步估算 600 步约需 4 天。

### 2026-12-09 12:20 (UTC+8) / 2026-12-08 23:20 EST
- 结果：正常，但**已发生一次分段轮转**。phase=training / **segment-002**，pipeline-state `restarts=1`、`action=resume`，从 `segment-001/update-000065-batch-000065.pt` 续跑；segment-001 跑到 update 68（11:43 末行）后于 11:52 切段，日志无 Traceback/OOM/NCCL/min-free → 属多段自动续跑，非崩溃。
- 主 2531125（17h57m）+ 新子 670329（train resume，27m，state=R，106% CPU，RSS 1.3 GB）存活。
- segment-002 处于预热：`output/segment-002/` 未创建、日志仅 LAUNCH 头，fd3 已到 shard-6 body.npz；read_bytes 15.46→15.64 GB / 25s（+134 MB），确认推进。
- **新基线**：分段续跑会丢弃最近未存档的 ≤4 步（save-every 5），update 66-68 需重跑；`ode-xxxxx.json` 指标在 `metrics` 子键下（顶层无 identity 字段），另有 `sft_reference` 与 `regressed_metrics`。
- 最近验证仍是 ode-000050：identity 0.6244 / worst 0.5949 / binding 0.7974 / pose 0.9742，regressed=False → patience 0；ode-000075 因切段尚未产生。
- 磁盘 1.9 TiB 可用（92% 已用，仍远超门槛）；load 5.28/6.91/14.27；无错误关键字。
- 下一步关注：segment-002 的 ode-sft 基线复验、update 75 第三次验证是否触发早停。

## ⚠️ 训练已被用户手动暂停（2026-12-10 15:40 UTC+8 / 02:40 EST）
- 用户要求「暂停训练，腾出算力」。已 SIGTERM 父 pipeline 2531125 + 子 train 3365375，两者均退出，无残留，GPU 已释放。
- 停机点 update 130/600；最后存档 `segment-003/update-000130-batch-000130.pt`（SHA256 168e203d…）。
- **后续巡检若发现进程不存在，属用户主动暂停，不是异常**。除非用户说已恢复训练，否则直接报告「训练处于用户暂停状态，无进程，最新存档 update-130」，不要告警、不要尝试拉起。
- 恢复时注意：不能用 launch-v2.sh（写 rl/ 目录），必须显式 --exp-root 指向 rl-direct-v1。
- 期间崩溃复盘：seg002@119、seg003@131 均为 SpatialReward 返回非 JSON 导致。
