# 冻结动作描述与多提示词探索

这条路径只训练 Qwen-Image-2.1 的图像策略 LoRA。离线描述器读取源图、SDPose 骨架、目标关键点及原指令，输出受限动作关系。编译器固定模板并写出 Prompt Bank。训练进程只读取已锁定的 Bank，不加载描述器。默认关闭，单提示词老配置和旧版热图仍可读。

## 模板与输入

[qwen_template.txt](qwen_template.txt) 来自服务器 `/data/shangguanrz/pic-edit-experiments/two/workflow-v2/prompts/qwen_template.txt`，按 LF 读取的 SHA256 为 `a55fced37afb730d717ada87c0d186e2b6431a31975f52e20e85c25f62c2d210`。双图编译版 `workflow-v2-dual-2ref-v1` 移除第 3、4 张人脸参考图的说明和禁止粘贴人脸参考的句子。在原占位符中补入旧动作替换、背景修复、摄影风格约束及动作描述。原始提示词逐字保留。只对双人姿态迁移清单使用该模板，原指令中的其他特殊要求不会自动翻译或提取。

普通模式 `deployment-compatible` 只收源图和骨架两份图像。目标真人图只允许用于显式的 `--evidence-mode oracle-reference`，训练时还必须在 YAML 设置相同的 `prompt_exploration.evidence_mode`，两个模式分开保存。旧小红书目标 B 图自由文本不能当成骨架描述。校验能检测签名和声明的来源是否一致，无法判断外部标注者实际看过哪些图片。

## 离线准备

在仓库根目录运行。以下命令只使用已有文件，`--manifest` 和 `--group-id` 可重复。每个输出需使用新路径。

```bash
entry=scripts/train/train_semantic_feedback_rl.py
inputs=(--manifest "$catalog/manifest.json" --group-id "$group")
python "$entry" prepare-prompt-bank "${inputs[@]}" --backend requests --output requests.json
python "$entry" prepare-prompt-bank "${inputs[@]}" --descriptions actions.json --output bank.json
python "$entry" validate-prompt-bank "${inputs[@]}" --prompt-bank bank.json
python "$entry" prompt-exploration-eval "${inputs[@]}" --prompt-bank bank.json --seeds 801 802 803 804 --output paired-plan
```

`actions.json` 按 group_id 索引。下面仅示范格式，哈希需取对应请求的 `request_sha256`，关系须来自该请求的实际证据。

```json
{
  "group-example": {
    "request_sha256": "<对应请求摘要>",
    "captioner": {"backend":"precomputed","model":"<描述器>","revision":"<固定版本>","parameters":{"temperature":0}},
    "description": {
      "person_mapping": [],
      "hand_interactions": [{"person":"p1","part":"left_hand","relation":"touches","other":"p2","other_part":"right_hand","evidence":"pose","confidence":0.94}],
      "spatial_relations": [],
      "occlusion_relations": [],
      "uncertain_details": []
    }
  }
}
```

示例关系会生成 “Person 1's left hand touches Person 2's right hand.”。p1、p2 按目标人体框中心从左到右编号，手脚按本人解剖学左右。显式映射使用清单组上的 `person_mapping`，例如 `[["p1","p2"],["p2","p1"]]` 表示源人物到目标人物。可用字段见 [templates.py](templates.py)。置信度低于 0.8、unknown、缺少目标 RGB 支持的深度、掌向与手指细节不写入指令。0.8 是初始过滤值，未做真实标注校准。没有可用动作证据时准备失败，旁边写入 failure.json，不自动切换回原始提示词。

本地描述可用 `--backend qwen-vl` 或 `--backend molmo3`，替换 `--descriptions` 并提供 `--model-path`、`--revision`。要求模型支持当前 Transformers 的 AutoModelForImageTextToText 和多图 chat template。模型目录的版本由调用者预先核验。仅加载一次，使用 eval、冻结参数和 inference_mode。其他获准后端可实现 [ActionCaptioner](captioner.py) 或导入同格式的离线描述。没有自动外发接口。

## 采样、回放与恢复

在原 `spatial-rl` 命令增加 `--prompt-bank bank.json --prompt-mode mixed_2_2_2_2`。选择 `--profile spatialflow` 时仍需传相同的父 LoRA 和 SHA256。每组 8 张，每批回放 1 次，保留现有全局 GDPO、空间损失与 Reference KL。仅支持独立空间训练，关闭纠错与蒸馏，拒绝联合训练和单样本桥接。

| 模式 | 分配 |
|---|---|
| original_only | 8 个原始指令 |
| single_rewrite | 8 个综合指令 |
| mixed_2_2_2_2 | 原始、手部、空间、综合各 2 个 |
| mixed_2_6 | 2 个原始及 6 个不同措辞的改写 |

种子由批次、组顺序和候选序号确定，提示词每批轮换一个位置。每组按唯一文本编码，验证视觉 latent 一致。Judge 只看到原始任务的共享 Rubric。所有候选在同一组内计算优势。详见 [spatial_rl.py](../spatial_rl.py)。

每组保留 `prompt_bank.json`、`prompt_assignments.json` 和 v2 版 `credit.json`。候选 `rollout.json` 的 `prompt_binding` 记录条件、任务、策略、种子与各摘要。回放和参考策略都通过 `condition_for(i)` 读取，SDE 概率公式不变。每步更新记录 LoRA 变化量、耗时和首次回放偏差。额外保存第 0、1、3、5、10 步检查点。恢复用原配置、原 Bank、相同清单及组顺序，传 `--resume <检查点>` 和新输出目录，`--updates` 表示追加步数。

配对入口默认只写清单。4 个条件 × 4 类指令 × 4 个相同种子对应 64 项。显式加 `--render --init-lora <权重文件> --init-sha <SHA256>` 才加载冻结策略出图，核对配对初始噪声并保存图像与轨迹摘要。独立评分和人工复核另行进行。CPU 测试使用模拟数据，没有真实评分、CUDA 回放、训练更新或质量结论。
