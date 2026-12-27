# 双人动作迁移中，深度图能否替代骨架？

从双人 RL 的四组 eval-40 留出样本里选了 1291（两人向外展臂，A、B 场景不同）和 1410（右侧人物抬膝，背景相近）。每组用两个种子，每个种子各生成一张骨架图引导的照片和一张深度图引导的照片。共 8 张，全部展示。

[打开本地对比页](report/index.html)可以查看原图和共用提示词。两组整图见 [1291](report/1291.jpg) 和 [1410](report/1410.jpg)。上排依次是 A、B、目标骨架、历史 RL 第 16 步结果和深度图。下排按种子配对。历史图带有不同的模型条件和提示词，只作参照。

## 结果

这两组里，保留 A 的背景并跟随 B 的动作时，骨架更稳。8 张图都检出两人。按画面对角线的 2% 计算，骨架命中 136/136 个关节，深度命中 114/136（83.8%）。放宽到 5% 后分别为 136/136 和 130/136。关节来自两组重复采样，不能视作独立样本。

| 任务 | 种子 | 骨架命中 | 深度命中 |
|---|---:|---:|---:|
| 展臂 1291 | 20261214 | 34/34 | 34/34 |
| 展臂 1291 | 20261215 | 34/34 | 34/34 |
| 抬膝 1410 | 20261214 | 34/34 | 15/34 |
| 抬膝 1410 | 20261215 | 34/34 | 31/34 |

1291 的四张图都做出了展臂。两张骨架版保留了 A 的棕榈树步道，两张深度版都出现 B 的弧形栏杆、路灯和左侧楼体。关节命中率看不出这项差异。

1410 的两张骨架版都抬起了右侧人物的膝盖。深度版第一张双脚落地，第二张抬膝，但右侧人物的帽子消失，双手伸向镜头。原动作提示词提到运动模糊，不能单凭这一组判断哪种输入更清晰。未做身份或画质定量评测。

## 输入与评分

- 服务器实验目录为 `/data/shangguanrz/pic-edit-experiments/RL/双人RL样本原生Qwen骨架与深度图对照-20261227`。上游为同级 `group-semantic-reward-rl/gpu1-forty-helium-r15-20261219T1030Z`。按任务 ID 和 manifest 核对 A、B、SDPose 骨架与历史 u16.png 的 SHA256。两组 A、B 的有效区域与原始帧解码后的 RGB 逐像素一致。
- 两臂显式输入 A 和一张控制图，使用 eval-40 的 original_prompt，保留动作和手势描述，把两处只适合骨架的指令改为共用说明。每对的文本、种子、画布、40 步和 true_cfg_scale=1.0 完全相同。Qwen 不接收 B 的 RGB。深度臂使用 B 整图的相对深度，近亮远暗，包含人物外形和背景信息。
- 原生基座 `/data/shangguanrz/pic-edit-models/Qwen-Image-2.1`，未加载 LoRA 或 Adapter。沿用上游 plan.json 的 24 项清单，SHA256 为 `12075ae6ef2eed213190c27893db7816893dcc409ba2094a6bd6b8a90db51139`。本次磁盘复核按文件名匹配，忽略清单排序差异。原图 720×960 和 720×1280，右侧补至 736，生成后裁回，保留无损 PNG。
- [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf/tree/5426e4f0f36572d16453bbda7a8389317b1bef99) 的 config.json、preprocessor_config.json 和 model.safetensors 放在服务器 data/dav2test27。权重 SHA256 为 `3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70`。深度模型按自身处理器推理，预测值双三次插值回 B 的有效尺寸，逐图线性映射到 0–255。
- 评分沿用 B 在 manifest 中的目标点。SDPose-Wholebody 和 YOLO11x 对生成图检测，geometry 134 转 Body17，按画面左右匹配。关节置信度至少 0.30，坐标有限且在原图内。目标有效点固定，生成漏检计失分。命中容差取原图对角线的 2% 和 5%。这项指标只衡量关节位置。

## 复现

在服务器实验目录执行以下命令，选择空闲 GPU，换用未占用的输出名。复跑前用下方命令复核权重，保留首次实验的 data/base.sha256。

```bash
Q=~/nihaochen/envs/qwen21/bin/python
S=/data/shangguanrz/pic-edit-experiments/姿态估计/four-skeleton-compair/.venv/bin/python
export PYTHONPATH=/home/shangguanrz/project/pic-edit
export LD_LIBRARY_PATH=/data/shangguanrz/tools/glimmer-20261222/driver/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=1
(cd /data/shangguanrz/pic-edit-models/Qwen-Image-2.1 && sha256sum -c /data/shangguanrz/LoRA/experiments/qwen21-hand-prior-lora/output/dual-20261128T053122Z/train-l1/base.sha256) &&
"$Q" scripts/compare.py repeat01 &&
"$Q" scripts/verify.py output/repeat01 &&
"$S" scripts/score.py output/repeat01
```

本次结果在 output/paired。case.json 记录输入路径、提示词和深度图哈希，verified.json 记录原图尺寸与像素哈希，scores.json 记录逐图得分。Windows 端在每个任务目录补齐 case.json 所列的四个参照 PNG 后，运行 `python scripts/board.py` 生成本次图版。原始素材和模型保留在服务器，不进 Git。
