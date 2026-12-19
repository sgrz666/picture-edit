# Mayradai 双 LoRA 推理实验交接

本轮只验证推理效果。已有两个 GPU 进程和一个离线评分进程，不要重复提交。接手后按下文检查实际状态。以 [README](README.md) 的 U100 双人脸部排查为上游。

## 目标与变量

判断 Quality 自身是否改善双人姿态迁移，ID 在 Quality 之上是否增加身份保持，以及结果是否取决于原生 FaceID。作者的[模型卡](https://huggingface.co/Mayradai/Qwen2.1_quality_lora/tree/698288b45ee689cc37aa207f1b562e6df431753b)推荐一般编辑用 Quality 1，换脸用 Quality 1 加 ID 0.6。本文的第二张输入是骨架，没有单独的人脸参考图。保留原 4Ref 提示、原 VAE 与 40 步 ODE，测试它在当前任务中的迁移表现。作者的 Turbo 换脸实验不能直接当作本轮预期。

- U100 路径为 `$W/../rl-direct-v1/output/segment-002/update-000100-batch-000100.pt`，SHA256 `45150cf8abe5dccd324685c1e364b8a98c1dc6d8690e880abcc1468fa708b16b`。源自双人 V7 S3 U3000、FoundHand 和单人 FaceID U7000 迁移后直接 RL。采用和上轮相同的历史起点做对照。
- `Q2.1_Quality_lora.safetensors`，rank/alpha 32/32，117487296 字节，SHA256 `f057cb05c9c16e6370d860e5ced8db4f920bd4b6d86435c51b3e3ec92d966dd4`。
- `Q2.1_id_lora.safetensors`，rank/alpha 16/16，58766944 字节，SHA256 `e51caf407d6661bca05f9e0e606f53e2a97c14e7d01bd0ea305a877a6e85a9a7`。
- 只改 Transformer 线性层前向输出。每份 352 个张量、176 个投影，32 层 Attention 和 16 层 MLP。原生 Hand 0.25，Body、PoseLink、Interaction 全为 1。seed 42，576×768。每张图单独挂载和撤下 LoRA，检查冻结参数版本。未更换模型或缓存。
- a 为 grass、table、heart，b 为 overlap、open。仅 grass 来自训练集。每个场景 6 张，命名中 f1 和 f0 表示原生 FaceID 的写入开关，不表示外部 ID LoRA 强度。

| 组别 | Quality | ID | 原生 FaceID 开 | 原生 FaceID 关 |
|---|---:|---:|---|---|
| 当轮基线 | 0 | 0 | plain-f1 | plain-f0 |
| 仅 Quality | 1 | 0 | quality-f1 | quality-f0 |
| 两份叠加 | 1 | 0.6 | both-f1 | both-f0 |

## Agent A　接管采样和故障恢复

先读仓库 AGENTS.md 与 docs/PAIR_DATA_AND_RL_SPEC.md。在 sg 运行以下命令。PID 仅作启动记录，以实际命令和日志为准。

```bash
cd /home/shangguanrz/project/pic-edit && git log -1 --oneline
W=/data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/native-v911-xiaohongshu-dual-sft-rl-20261208-v1/probe-20261219T0800Z
cd "$W"
M=mayradai-20261219T1346Z
F=face-audit-20261219T1243Z
N=split-global-20261219T1100Z
P=~/nihaochen/envs/qwen21/bin/python
export PYTHONPATH="$W/../../../../推理消融/adapter推理消融/source:$W"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
ps -p 860192,860193,863582 -o pid,stat,etime,args
for i in a b second; do tail -c 900 "$M/$i.log"; echo; done
find "$M/a" "$M/b" -name '*.png' | wc -l
find "$M/landmarks" -mindepth 2 -name '*.json' | wc -l
sha256sum "$M"/weights/*.safetensors
```

检查日志中的 `Loaded 176 176`，再确认首个 quality 和 both 的实际调用。a 预期 18 张，b 预期 12 张。两卡分别为物理 GPU 1、2，检查占用后再安排任何重跑。两个日志写着 Loading U100 时可能正在逐文件验 SHA。先看进程、磁盘读取和报错。每张图需同时有 PNG 和同名 JSON。

仅在确认某分片已退出且未完成时恢复。原脚本要求新目录。新建带时间戳的恢复根，绑定同一份已验 SHA 的 weights，按未完成的场景重跑整套 6 张，保留失败产物。把各场景的完整结果和对应 lock 汇到单独的新根，记录每组来源，不能跨运行拼接单个配置。脚本参数如下，恢复时用新根和实际未完成场景代替示例。不要直接对正在跑的目录执行。

```bash
# CUDA_VISIBLE_DEVICES=1 "$P" -u mayradai_sweep.py "$NEW" a grass table heart
# CUDA_VISIBLE_DEVICES=2 "$P" -u mayradai_sweep.py "$NEW" b overlap open
```

## Agent B　独立评测和完整性验收

用 A 的 W、M、N、F、P 及环境。现有 `mayradai_second.py` 是本地 [face_second.py](scripts/face_second.py) 的同 SHA 副本，正在等图。它用 CPU 对 30 张图跟踪评分，最长等 5400 秒。若超时，先检查 30 张图是否完成。已退出且缺分数时，使用独立新根，令 a、b 指向确认好的场景结果，运行 `"$P" -u mayradai_second.py "$N" "$NEW" "$F"`。F 提供上次锁定的人脸框，N 提供原始源图和离线目标图。目标 RGB 不参与生成。原始姿态评分使用 SDPose-Wholebody + YOLO11x，身份为 SCRFD + GlintR100，独立复核为 w600k_r50 和五点 NME。

30 张 PNG、30 份采样记录和 30 份独立评分齐全后，在 W 运行：

```bash
"$P" -B mayradai_verify.py "$M" "$F" "$M/verified-$(date -u +%Y%m%dT%H%M%SZ)"
```

[验收脚本](scripts/mayradai_verify.py)核对 30 张图的 SHA、条件、初始噪声、加载层和独立评分，导出 60 条逐人记录及配对变化。若恢复过，M 使用已经汇总并验证的根。另核对每个场景 f0 和 f1 的原生 FaceID 实际写入量，检查两份无 LoRA 基线相对上轮 repeat 和 face-off 的复跑漂移。错误、漏检、交换、身份坍缩单列。每图的姿态和背景分在 CSV 中出现两次，统计前按图去重。

## Agent C　看图和结论

等 B 验收后把结果复制到实验本地 output 的同名目录，保留 a、b、landmarks 和验收文件。参照 [上一轮页面](scripts/face_board.py) 做新的对照页，保留原来的页面。按场景切换源图、目标骨架、6 张整图和两行同尺度脸部裁剪。展示逐人 Glint、w600k、五点 NME 和局部清晰度。检查眼睛和嘴、串脸、换衣、旧手残留及非编辑区域重绘。不要把锐度等同于身份或自然度。

先在各自的 f0、f1 下比较 quality−plain 和 both−quality，再评估 both−plain。单列验证集 4 对，报告逐人有效数量、胜负、配对均值和中位数。对照姿态、手势、双人检出和 Source A 背景 L1。只有两套识别器方向一致、目视没有明显副作用时才推荐继续。若身份分提升伴随明显姿态退化，列出例图并保留基线。最终交付图板、指标、失败记录和建议。只提交本任务脚本与 README，权重、图片和包含人脸的结果留在服务器和本机。

## 可选复核

先完成上面的 30 张。若出现值得复核的配置，建议追加 seed 43，以同一原生 FaceID 状态比较胜出配置和无 LoRA，共 10 张。同步更换采样种子、原始噪声校验和参照目录，不能直接复用 seed 42 的验收脚本。若双 LoRA 改善身份却损伤姿态，可另试 ID 0.4。追加对照不属于已启动批次。暂不训练、不调整生产配置、不引入第三份 LoRA。
