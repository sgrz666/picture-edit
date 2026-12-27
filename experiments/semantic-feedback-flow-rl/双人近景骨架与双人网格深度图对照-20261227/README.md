# 原生 Qwen 双人动作迁移，骨架和双人 mesh 深度对照

[本地原图对照页](report/index.html)按任务列出 A、目标 B、SDPose 骨架、双人 mesh 深度和所有结果。点击图片打开 PNG，展开下方选项可以在同一位置切换图片。旧样本还附上[上轮整图深度实验](../双人RL样本原生Qwen骨架与深度图对照-20261227/README.md)的结果。

## 结果

3 组近景、每组 2 个种子，骨架命中 131/140 个目标关节（93.6%），双人 mesh 深度命中 114/140（81.4%）。这批图里骨架更稳。1291 的场景变化说明，上一轮从整张 B 估计深度的结果不能直接代表人体网格深度。

| 任务 | 骨架命中 | mesh 命中 | 骨架背景误差 | mesh 背景误差 |
|---|---:|---:|---:|---:|
| [026 双人比 V](report/026.jpg) | 46/48 | 43/48 | 5.58 | 73.83 |
| [1387 湖边靠头](report/1387.jpg) | 51/52 | 43/52 | 6.20 | 6.31 |
| [319 蛋糕前伸手](report/319.jpg) | 34/40 | 28/40 | 5.66 | 5.60 |
| [1291 展臂复测](report/1291.jpg) | 68/68 | 68/68 | 10.82 | 11.31 |
| [1410 抬膝复测](report/1410.jpg) | 68/68 | 51/68 | 5.15 | 6.20 |

026 的 mesh 版一次生成白底，一次保留街景，背景误差分别为 141.21 和 6.45。1387 两次都保留了湖景，第二次却把右侧人物的白色马甲改成黑色。319 两种输入都保留了蛋糕和蜡烛，mesh 版的手部位置偏差更明显。026 的三张图和 319 的两张 mesh 版图各检出三个框，评分按面积取前两人。额外检测框不能直接视作新增人物。

1291 改用 mesh 后，两个种子都保留了 A 的棕榈树步道。背景误差从整图深度的 68.27 降至 11.31。1410 第一个种子恢复了抬膝，第二个种子双脚落地，分别命中 34/34 和 17/34。

## 哪些像素进入了模型

每次只给原生 Qwen-Image-2.1 两张图，即 A 和一张控制图。B 的 RGB 用于展示和核对，生成只用它对应的几何。骨架取自 RL 当时的 SDPose 条件。两个种子为 20261214、20261215，每对共用双图改写提示词和种子。沿用上一轮的共用说明，彩色骨架按关节读，灰度图近亮远暗。40 步，true_cfg_scale=1.0，不加载 Adapter 或 RL LoRA。A、B 有效区与数据集原帧逐像素一致，补边至 32 的倍数，结果裁回原尺寸并存为 RGB PNG。

双人深度取自目标帧的 `sdpose_opt_pen` 几何缓存。每帧有两个各含 10475 个顶点的 SMPL-X 网格和一套相机内参。复用 nvdiffrast 已渲染的 16 位毫米深度，未重新拟合网格。检查合成前景是否等于两个人物掩码的并集，核对人物归属图，再逐像素检查合成深度是否等于两个人中较近的有效深度。最大差异 1 毫米。两人共用前景深度范围，最近映为 255，最远映为 32。5 张图的背景和补边全部为 0。mesh 只包含人体，不含衣服外轮廓、头发、帽子和道具，无法表示蛋糕对身体的遮挡。深度由拟合姿态得到，未验证真实距离。

## 样本和指标

从双人 RL 的 69 组候选中按目标人体占比和两人框中心的水平间距排序，目视选了 3 组不同动作。026 和 1387 来自 RL 训练池，319 来自留出池，人体占比分别为 27.6%、24.8%、48.5%。此外复测上轮的 1291 和 1410，均为留出样本。新近景两臂都跑，旧样本只新增 mesh 版，复用原实验有相同 manifest、提示词和种子的骨架版、整图深度版。共新生成 16 张，复用 8 张。选样不随机，两个种子共用目标，不能据此推断总体优劣。

SDPose-Wholebody 和 YOLO11x 按 geometry 134 转 Body17。目标可见点固定，置信度至少 0.30，坐标有限且在原图内。按面积取最大两人后按左右位置匹配，漏检计失分，多余检测数另记。表内命中距离不超过原图对角线的 2%。背景误差是历史 background_support.npy 区域内生成图与 A 的 RGB 平均绝对差，范围 0–255，越小越好。该区域排除了 A 和目标人物及其边缘。此指标也会受人物越界和亮度变化影响。没有对脸部身份和手指质量单独评分。

## 复现与文件

服务器实验目录为 `/data/shangguanrz/pic-edit-experiments/RL/双人近景骨架与双人网格深度图对照-20261227`。上游条件取自同级 group-semantic-reward-rl 下的 gpu1-forty-helium-r15-20261219T1030Z，双图改写取自 two-image-q4-20261219T032337Z/audit.json。data/plan.json 锁定 5 个任务，data/任务号/case.json 记录帧号、提示词、控制图与网格哈希。output/paired/scores.json 保存 24 张图的逐图分数和哈希。图片、模型和日志留在实验机器上。

Qwen 基座为 `/data/shangguanrz/pic-edit-models/Qwen-Image-2.1`，24 项清单 SHA256 为 `12075ae6ef2eed213190c27893db7816893dcc409ba2094a6bd6b8a90db51139`。在服务器实验目录执行以下命令，复跑时使用未占用的名称，先核对基座。沿用已校验的 data 和 logs/base.log。若需从上游重建输入，在同级新实验目录准备 scripts、logs、data、output 和 data/plan.json，运行 select_cases.py 后核对 pool.json 中的任务 ID，按本次排序执行 prepare.py 38 39 4 7 0。新目录需将 sha256sum -c 成功日志保存到 logs/base.log，并在成功后追加一行 verified。

```bash
export LD_LIBRARY_PATH=/data/shangguanrz/tools/glimmer-20261222/driver/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH
export PYTHONPATH=/home/shangguanrz/project/pic-edit
Q=~/nihaochen/envs/qwen21/bin/python
S=/data/shangguanrz/pic-edit-experiments/姿态估计/four-skeleton-compair/.venv/bin/python
PIN=/data/shangguanrz/LoRA/experiments/qwen21-hand-prior-lora/output/dual-20261128T053122Z/train-l1/base.sha256
set -e -o pipefail
(cd /data/shangguanrz/pic-edit-models/Qwen-Image-2.1 && sha256sum -c "$PIN")
CUDA_VISIBLE_DEVICES=2 "$Q" -u scripts/generate.py repeat01 plan.json 2>&1 | tee logs/repeat01.log
CUDA_VISIBLE_DEVICES=0 "$S" scripts/score.py output/repeat01
"$Q" scripts/verify.py repeat01 repeat01.log
```

本次运行用 paired 和 generate.log。Windows 本地保留 data、output/paired，执行 `python scripts/review.py` 即可生成本次图版，需系统字体微软雅黑。
