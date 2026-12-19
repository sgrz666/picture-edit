# Native V7 迁移权重与双人手部提示词生产规范（v2.2）

> 本文件由根 [`AGENTS.md`](../AGENTS.md) 拆分而来，保留具体 checkpoint SHA、启动参数与校验细节。

## 1. Native V7 系训练默认初始化（2026-11-22 指定）

- **默认初始化权重**：`/data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/native-v7-singlepair-overfit-20261117-v1/initialization/bilibili20k-v7-dual192new.pt`
- **SHA256**：`17b23faec7c39c1c8e0b99f4bd05b82bbfe646eb3695a9336459d44796c72331`
- **来源**：1054 键继承 Bilibili20k `d1a655a8…`，89 个 V7 新模块键取自双人 192 分支最终权重 `eca8f5ec…` 的训练值，迁移报告与脚本同目录。
- **使用纪律**：此后新建 native v7 系训练默认从该权重初始化；双人 192 步分支（`eca8f5ec…`）不再直接作为扩大训练的整包初始化，只作为对照与其新模块训练来源。备选变体 `bilibili20k-v7.pt`（`f53ec451…`，89 键为 v7.pt 未训练初始态）仅用于标注的对照。产出新迁移产物时必须逐张量回读校验并通过 `NativeFullRuntimeV7.from_checkpoint` 严格重建后方可使用；每次使用前仍须核对磁盘上是否有更新的合格迁移产物。

## 2. 双人手部提示词批量生成规范（v2.2，2026-12-14）

- **默认模型**：锁定 `/data/shangguanrz/pic-edit-models/Qwen-Image-2.1-PE-MTP-Q4_K_M/`（8 图视觉真值实测 4.38/5.0，优于 `Qwen3-VL-8B-Instruct` 3.00、`MiniCPM-o-4.5` 3.50、`Qwen2.5-VL-7B` 2.06、`Qwen3-VL-4B` 1.69；严禁用 4B 做双人手部描述，存在高频左右手自相矛盾）。
- **`llama-server` 启动参数**：必带 `--mmproj-offload`、`--image-min-tokens 1024`、`--reasoning off --reasoning-format deepseek`，单进程稳态用 `--parallel 1 -c 8192 --no-context-shift --spec-type draft-mtp --spec-draft-n-max 2`（严禁 `--no-mmproj-offload` 拖垮 CPU）。
- **请求参数**：沿用共享指令原文（**禁止在 system prompt 写 `"Do not alter / Preserve"` 等否定词示例**，会诱发尾部复读），必传 `chat_template_kwargs={"enable_thinking": False}`、`stop=["\n"]`（阻断段后 4000 词复盘）、`max_tokens=340`、`repeat_penalty=1.05` 及递进重试温度 `0.2→0.8`。
- **v2.1 六项文本门禁 + v2.2 SDPose 几何一致性校验**（落盘前强制通过，按 `target_rgb_path` 目标 B 图去重缓存）：
  1. 自动剥离末尾非手部保持套话（`Keep/Preserve/Do not alter/Do not describe`）与画面字幕/水印保持句；
  2. 扩展性别/年龄词零命中；
  3. 零段内思考/字数元文本泄漏（`wait`/`let me`/`re-examine`/`(XX words)` 等）；
  4. 零非英文字符（CJK/韩文/日文）；
  5. 单段、句尾标点完整、引号闭合、无 8-gram 复读、词数 `50–240`；
  6. **SDPose 134 点几何一致性门禁**：按躯干 X 坐标严格左右排序双人，校验人物归属、左右手、大腿/头部/肩部接触、高度矛盾及虚构牵手；命中冲突时自动注入纯空间指代 SDPose 几何事实锚点并要求省略低证据/遮挡手细节后定点重描述，复检通过方可落盘；
  7. `prompt_meta.json` 记录 `model`、`inference_mode`、`raw_words`、`boilerplate_stripped`、`cache_hit`、`reused_from_pair_id` 及 `geom_check_version`/`geom_status`/`keypoints_json`。
- **参考实现**：`scripts/audit/sdpose_prompt_geom_audit.py`、`scripts/data/{xhs_full_v2.py, repair_prompts_v22_geom.py}` 及远端 `/data/shangguanrz/datasets/xiaohognshu(two-rl)/q4km_prompts_v2/scripts/`。
