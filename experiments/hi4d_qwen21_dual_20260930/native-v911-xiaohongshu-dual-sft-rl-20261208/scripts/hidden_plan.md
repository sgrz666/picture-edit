# V9.1.1 双人 U100 干净轨迹查询消融计划

要验证的是，Adapter 反复读取已受控制的目标 Hidden，会不会放大背景漂移或损伤人物细节。先以 D2 对 B 为主比较，D1 和 C 检查强度，D3 看其他全局分支，D4、D5 定位时段。本轮仍使用动态 Query，不能据此判定静态几何能否取代它。

## 对照和输入

锁定 [历史扫描](../README.md) 的 `split-global-20261219T1100Z`。双人 V7 S3 U3000、FoundHand 和单人 FaceID U7000 移植至 V9.1.1 后直接 RL，使用通过 25 对 ODE 门禁的 `rl-direct-v1/output/segment-002/update-000100-batch-000100.pt`。已回读 SHA256 `45150cf8abe5dccd324685c1e364b8a98c1dc6d8690e880abcc1468fa708b16b`，复跑前重新核验。不要替换为后续 RL 权重。

同一 Qwen 2.1、4Ref、576×768、seed 42、40 步确定性 ODE。验证集为 open、overlap、heart、table，另列训练集 grass。历史 a 存 grass、table，b 存 open、overlap，d 存 heart。C 取 c，heart 取 d。除 A 外 Hand 0.25、FaceID 1，保留路由、条件和调度。

| 组 | 改动 | 目的 |
|---|---|---|
| A base | 全旁路，独立演化 40 步 latent | 重放并缓存原生目标特征 |
| B full | 三条全局分支均为 1，读取受控 Hidden | 重放，记录每步每层各分支写回前 RMS |
| C weak-body | Body 0.25，其余同 B | 直接复用历史图和评分 |
| D1 body-raw | 仅 Body 换 A 的 Query，不缩放 | 测自然变化 |
| D2 body-match | 同 D1，逐步逐层匹配 B 的 Body RMS | 控制残差总幅度 |
| D3 global-match | Body、Interaction、PoseLink 的目标查询都取 A，分别匹配 B | 测联合变化，PoseLink 参考 K/V 保持原路径 |
| D4 early-match | 只在第 1–20 步做 D2 | 测前半程 |
| D5 late-match | 只在第 21–40 步做 D2 | 测后半程 |

A 与受控轨迹仅共享初始噪声、输入和时间网格。按步、层、目标 token 顺序缓存 A 的 LayerNorm + Projection 输出，PoseLink 另存目标 Hidden。D 保留自身主干和 latent，仅替换指定查询。等幅时在写回前按 B 与当前残差 RMS 的比值缩放，使用整个目标序列的单个标量，不匹配方向或逐像素幅度。

## 在 sg 执行

已停止的 `hidden-d-20261219T1345Z` 只有加载记录，未出图。三个脚本通过本地语法检查，尚未完成 GPU 验证。先只跑 open，核验后复用该样本，另跑其余四组。共 25 张 D 和 10 张 A/B 重放。先查显存，NVML 不可用时用 PyTorch 的 `torch.cuda.mem_get_info`。用 scp 将本目录三个 hidden_*.py 直接传到新建的 W/N 目录，不改旧快照。W 已有 paired_forty.py、rollout_u100.py、split_global.py。

```bash
set -eu
RUN=/data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/native-v911-xiaohongshu-dual-sft-rl-20261208-v1
W=$RUN/probe-20261219T0800Z
cd "$W"
P=~/nihaochen/envs/qwen21/bin/python
N=hidden-d-$(date -u +%Y%m%dT%H%M%SZ)
mkdir "$N"
echo "$W/$N"
# 在本地用 scp 上传三个脚本后，在同一终端继续
export PYTHONPATH="$W/../../../../推理消融/adapter推理消融/source:$W" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES="${GPU:?先设置空闲卡号 GPU}"
"$P" -m py_compile "$N"/hidden_*.py
"$P" -B "$N/hidden_d.py" "$N/pilot" open
# 确认 pilot 通过下方验收后继续
"$P" -B "$N/hidden_d.py" "$N/rest" overlap heart table grass
"$P" -B "$N/hidden_appearance.py" "$N"
```

把 pilot、rest、appearance 复制回本实验的 `output/<N>/`，与历史扫描同级。在实验目录执行 `python scripts/hidden_review.py output/<N>`，生成 results.csv、summary.json 和 index.html。重跑用新目录。若遇校验失败，先排查来源，不跳过校验。

## 验收与解读

- 核对条件、输入、评测器、噪声 SHA、40 个时间点及 A/B 重放 PNG SHA。检查 target mask、body_gate_reason、非零写入和替换计数。每图 Body 1280 个位置，Interaction 与 PoseLink 各 240，半程替换 640 个 Body 位置。等幅相对误差至多 1e-5。检查 D 与 B 的图像差异及 Query 差异，完全相同须排查干预是否生效。
- 用锁定的 SDPose-Wholebody + YOLO11x、geometry134、阈值 0.30 和原评分器。主指标为 Source A 可靠背景 L1。逐对报告 D2−B 及改善组数，另列姿态、局部手势、身份、绑定、人数和 DINOv2 外观。餐桌无有效手势，不填零。看原图中的旧肢体、衣服、脸和背景。分别给四组验证均值和五组总均值。
- 若 D2 多数场景优于 B 且姿态、外观和身份没有一致退化，支持受控轨迹的查询有副作用。若仅 D1 改善，优先查幅度。若 C 更好，优先比较弱控制的收益与代价。小样本、单种子不下普遍结论。
- D 同时改变层内反馈和跨步 latent。若有稳定信号，另做 D6，在每个受控 latent 上额外跑一次无注入前向，仅取当步干净 Query，匹配 B 幅度，区分层间反馈与跨步累积。D6 尚未实现。要判断动态查询能否取消，另做同父、等预算的静态几何训练对照。
