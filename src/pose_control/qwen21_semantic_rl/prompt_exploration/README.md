# 冻结动作描述与多提示词探索

这条路径只训练 Qwen-Image-2.1 的图像策略 LoRA。离线描述器读取源图、SDPose 骨架、目标关键点及原指令，输出受限动作关系。编译器固定模板并写出 Prompt Bank。训练进程只读取已锁定的 Bank，不加载描述器。默认关闭，单提示词老配置和旧版热图仍可读。

## 模板与输入

[qwen_template.txt](qwen_template.txt) 来自服务器 `/data/shangguanrz/pic-edit-experiments/two/workflow-v2/prompts/qwen_template.txt`，按 LF 读取的 SHA256 为 `a55fced37afb730d717ada87c0d186e2b6431a31975f52e20e85c25f62c2d210`。双图编译版 `workflow-v2-dual-2ref-v3` 保留共享模板的固定约束，移除缺少输入的人脸参考图说明。新 Bank 使用 `dual-actions-v3` 和 `prompt-bank-v3` 签名。请保留历史快照，新任务重新导出请求并编译。

`immutable_constraints` 可写在条件组或 `build-real-catalog` 的选择文件内。缺省时每个改写都保留完整原指令。显式填写时必须是原指令中逐字出现的非空语句列表，所有改写保留这些语句。请完整列出需要保留的约束。原始提示词和 Judge 使用原文和条件清单中明确指定的人物映射，不接收改写结果。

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
      "hand_interactions": [],
      "spatial_relations": [{"person":"p1","part":"left_hand","relation":"above","other":"p2","other_part":"right_elbow","evidence":"pose","confidence":0.94}],
      "occlusion_relations": [],
      "uncertain_details": []
    }
  }
}
```

示例在目标关节位置支持时生成 “Person 1's left hand is above Person 2's right elbow.”。p1、p2 按目标人体框中心从左到右编号，手脚按本人解剖学左右。显式映射使用清单组上的 `person_mapping`，例如 `[["p1","p2"],["p2","p1"]]` 表示源人物到目标人物。可用字段见 [templates.py](templates.py)。置信度低于 0.8、unknown、缺少证据的深度、掌向与手指细节不写入指令。0.8 是初始过滤值，未做真实标注校准。没有可用动作证据时准备失败，旁边写入 failure.json，不自动切换回原始提示词。

可在组或选择文件的 `action_evidence` 数组中提供推理时可用的结构化关系。每项包含 `kind`、`source_sha256`、`available_at_inference: true`、`person`、`part`、`other`、`other_part`、`relation`、`confidence`。`depth` 支持前后位置，`visibility` 支持遮挡，`pose3d` 支持前后、掌向与手指状态。描述条目的 `evidence` 填对应的 kind，人物、部位、关系必须逐项匹配且双方置信度至少为 0.8。缺少证据的关系不会写入指令。输入是预先提取的关系及其来源摘要，编译器不读取原始深度图或重建三维骨架。来源文件需由生产者核验，禁止从训练目标 RGB 补推理条件。

[几何复核](grounding.py) 读取 SDPose 134 槽位，以有效点的平均纵坐标判断上下关系，邻近和连接检查使用默认画布对角线的 0.08 作为距离上限。手腕连接还必须同人同侧。单凭姿态相邻不能确认接触。`touches` 需要 `visual_contact`，`holds` 同时需要 `visual_contact` 和 `grasp_pose`，人物、部位与关系均须匹配。未通过的几何描述在 Bank 中记录为 `rejected_relations`。全部动作无有效证据时拒绝编译。

每条外部关系的 `source_sha256` 指向清单目录下的 `evidence/<摘要>.json`。回执字段为 `schema`（固定 `action-evidence-v1`）、`source_sha256`（源图 A）、`pose_sha256`、`producer`、非空 `inputs` 和 `facts`。`producer` 和每个输入都含清单内相对路径 `path` 和 `sha256`。`facts` 存放去掉回执摘要字段的原关系。准备与加载时重新验证文件和关系，不执行生产者代码。无法仅凭摘要证明上游推理真实发生，仍需可信数据来源。

本地描述可用 `--backend qwen-vl` 或 `--backend molmo3`，替换 `--descriptions` 并提供 `--model-path`、`--revision`。要求模型支持当前 Transformers 的 AutoModelForImageTextToText 和多图 chat template。模型目录的版本由调用者预先核验。仅加载一次，使用 eval、冻结参数和 inference_mode。其他获准后端可实现 [ActionCaptioner](captioner.py) 或导入同格式的离线描述。没有自动外发接口。

## 采样、回放与恢复

在原 `spatial-rl` 命令增加 `--prompt-bank bank.json --prompt-mode mixed_2_2_2_2`。选择 `--profile spatialflow` 时仍需传相同的父 LoRA 和 SHA256。每组 8 张，每批回放 1 次，保留现有全局 GDPO、空间损失与 Reference KL。仅支持独立空间训练，关闭纠错与蒸馏，拒绝联合训练和单样本桥接。

| 模式 | 分配 |
|---|---|
| original_only | 8 个原始指令 |
| single_rewrite | 8 个综合指令 |
| mixed_2_2_2_2 | 原始、手部、空间、综合各 2 个 |
| mixed_2_6 | 2 个原始及 6 个模板变体，后 3 个复用已验证的动作描述，只改变强调句，不计作 6 次独立模型采样 |

种子由批次、组顺序和候选序号确定，提示词每批轮换一个位置。每组按唯一文本编码，验证视觉 latent 一致。Judge 只看到原始任务的共享 Rubric。所有候选在同一组内计算优势。详见 [spatial_rl.py](../spatial_rl.py)。

每组保留 `prompt_bank.json`、`prompt_assignments.json` 和 v2 版 `credit.json`。候选 `rollout.json` 的 `prompt_binding` 记录条件、任务、策略、种子与各摘要。回放和参考策略都通过 `condition_for(i)` 读取，SDE 概率公式不变。每步更新记录 LoRA 变化量、耗时和首次回放偏差。额外保存第 0、1、3、5、10 步检查点。恢复用原配置、原 Bank、相同清单及组顺序，传 `--resume <检查点>` 和新输出目录，`--updates` 表示追加步数。

配对入口默认只写清单。4 个条件 × 4 类指令 × 4 个相同种子对应 64 项。显式加 `--render --init-lora <权重文件> --init-sha <SHA256>` 才加载冻结策略出图，核对配对初始噪声并保存图像与轨迹摘要。独立评分和人工复核另行进行。CPU 测试使用模拟数据，没有真实评分、CUDA 回放、训练更新或质量结论。
