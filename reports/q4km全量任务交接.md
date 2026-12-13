# 交接：小红书双人数据集 q4km 手部描述撰写（供其他 agent 接手探索）

> 状态截至 2026-12-13。目标、资产、脚本、坑、当前进度与待决策项均在下文。以磁盘实测为准，旧记录只作线索。

## 1. 任务目标

对 RL 双人数据集 `pairs/pairs.jsonl` 的全部 **9973 对**写手部交互提示词文本（**不生图**）：

1. 用 VLM（q4km 流程）只看每对的**目标姿态图** `target_rgb_path`（B 图），生成纯空间指代的手部描述（左右指代、禁性别/年龄词）；
2. 把描述填入共享 Qwen 模板的 `{hand_interaction_description}` 占位符，得到完整 prompt；
3. 逐对落盘。要求全量统一模板、断点续跑、不覆盖既有产物、不动 `pairs.jsonl` 与 frames。

用户明确口径（2026-12-13 确认）：
- 范围是 **9973 对全量**（RL 数据集），不是 earlier 的 430 对（two-man-data）；
- 产物写**独立子目录**，不写回 jsonl；
- 已完成的前 20 对（旧模板，位于 `xiaohongshu/two-man-data/q4km_hand_prompts`）**不覆盖**，本目录全部用新模板重生成。

## 2. 关键路径与资产

| 项 | 路径 / 值 |
|---|---|
| 数据集根 | `/data/shangguanrz/datasets/xiaohognshu(two-rl)` |
| 输入 jsonl | `pairs/pairs.jsonl`（9973 行，字段 `pair_id`, `note_id`, `source_tag`, `target_rgb_path` 等） |
| 目标图 | 每行 `target_rgb_path`（B 图 = 目标姿态），全部实测存在 |
| 产物根 | `q4km_prompts_v2/`，每对 `results/<pair_id>/prompt/{hand_description.txt, generation_prompt.txt, prompt_meta.json}` |
| 全量脚本 | `q4km_prompts_v2/scripts/xhs_full_v2.py` |
| 对比脚本 | `q4km_prompts_v2/scripts/compare_4b_vs_q4.py` |
| q4km 指令（共享） | `/data/shangguanrz/pic-edit-experiments/two/workflow-v2/prompts/q4km_hand_instruction.txt` |
| Qwen 模板 V2（共享） | 同目录 `qwen_template.txt`（英文实际输入）+ `qwen_template.zh.txt`（中文对照） |
| 运行环境 | `/home/shangguanrz/nihaochen/envs/qwen21/bin/python`；GPU1 (RTX 6000D) |

## 3. 当前进度（实测）

- 已产出 **36 对** `generation_prompt.txt`：pair_001–030 用 **Q4_K_M（9B）** 生成，pair_032–036 用 **Qwen3-VL-4B** 生成（31 是 Q4 但重试多次）。
- **3 对 FAILED.txt**（重试 5 次仍未通过校验，见 `results/*/prompt/FAILED.txt`）。
- 无写进程在跑。
- 存活服务：
  - `18964` = Qwen3-VL-4B-Instruct-Q8_0（常驻 7.7h，健康，CPU 0.8%）；**对话端点需 Bearer key**：`/data/shangguanrz/lvjy/dual_dataset_v1/tmp/review_key`（48 字符）；健康端点不需要 key。
  - `18985` = Q4_K_M 无 reasoning 版（脚本自启残留，健康）。
  - `18975/18980` 的旧 Q4 服务已杀。
- 同图对比资产：`compare_4b_vs_q4/` 下 3 对（pair_001/002/006），各含 `q4km_q4_desc.txt`、`qwen3vl_4b_desc.txt`、`target_B.jpg`。
- 本地可视化（Windows）：`D:\codeplus\pictureedit\reports\` 下 `xhs_q4km_prompt_review.html`（20 对 A/B/prompt 中文）、`xhs_pair001_full_prompt_chain.html`（pair001 四段链路）、`xhs_4b_vs_q4km_compare_zh.html`（4B vs Q4 同图对比）。

## 4. 脚本用法

```bash
# 全量续跑（Q4_K_M，复用 18985 无 reasoning 服务）
cd /data/shangguanrz/datasets/xiaohognshu(two-rl)/q4km_prompts_v2/scripts
nohup /home/shangguanrz/nihaochen/envs/qwen21/bin/python -u xhs_full_v2.py \
  --gpu 1 --port 18985 >>../logs/full_run.log 2>&1 </dev/null &

# 全量续跑（Qwen3-VL-4B，需 key）
nohup /home/shangguanrz/nihaochen/envs/qwen21/bin/python -u xhs_full_v2.py \
  --gpu 1 --port 18964 \
  --api-key-file /data/shangguanrz/lvjy/dual_dataset_v1/tmp/review_key \
  >>../logs/full_run_4b.log 2>&1 </dev/null &

# 分批：--start 1000 --limit 500 ；自启 server：去掉 --port（默认 0），冷加载受 swap 满影响会 >900s
# 查进度：find results -name generation_prompt.txt | wc -l
```

脚本关键逻辑：读 jsonl → 跳过已有 prompt（断点续跑）→ 喂 B 图 + 共享指令 → 校验 60–170 词/单段/性别词零命中，最多 5 次重试（seed 42–46）→ 填 V2 模板 → 落盘三文件（含 target SHA、两模板 SHA、词数、重试记录）。

## 5. 已探明的问题与坑（重要）

### 5.1 速度问题与根因（实测数据）
- 之前 20 对 Q4_K_M：**中位 20.7s**（min 10.3 / max 38.9），并非用户印象中的 5s；5s 只出现在 B 图姿态高度重复、MTP 投机解码高命中时。
- 慢的主因：Q4_K_M（9B）约 **50% 请求先吐 4000–5500 词自我分析**（"Let me analyze…"）→ 超词数被校验拒绝 → 重试，每次空耗 90s。accept/reject 曾达 27/28。
- **server 老化**会加剧：运行 1.5h 后 CPU 累计 66min、613% 占用，每对拖到 2–4min。
- 尝试过且**无效**：① `--reasoning off` 重启 server（模型把分析直接写进 content）；② 指令开头加"只输出最终段落、禁止分析"硬约束（V3，SHA c365ca45…）——仍吐 5529 词。结论：Q4_K_M 量化模型固有行为，参数/提示词都压不住。

### 5.2 两模型同图对比结论（pair_001/002/006）
- **Qwen3-VL-4B（18964）**：1.6–3.3s/对、全一次通过、68–89 词、格式干净；但 **pair_001 把女生扶头的左手写成 right hand**，且漏细节（pair_006 漏垂手半握拳）。快约 10 倍。
- **Q4_K_M（9B）**：左右手指派更准、细节更全（117–150 词），但慢、约一半请求空耗在废话重试。
- pair_002 两模型都正确；pair_001 的 Q4 全对、4B 有指派错。
- 详细中文对照见本地 `xhs_4b_vs_q4km_compare_zh.html`。

### 5.3 环境与工程坑
- **SSH 频繁重置**（exit 255 / Connection reset），长命令易被 SIGTERM；用 nohup 脱离终端 + 短连接查状态。
- **swap 长期 39G 全满**，共享节点常态；清页缓存 `echo 3 | sudo -n tee /proc/sys/vm/drop_caches` 曾有效；无 sudo 时不要强求。
- **Q4_K_M 自启冷加载**在 swap 满时卡 `folio_wait_bit_common` >900s；复用常驻服务更稳。
- **heredoc 会把 `\n` 污染成 `/n`**：改远端脚本一律本地编辑后 scp 直传，改后 `py_compile` / `ast.parse`。
- 18964 的 Bearer key 在 `--api-key-file tmp/review_key`（相对其 cwd `/data/shangguanrz/lvjy/dual_dataset_v1`）。
- 节点上他人进程占内存（IDE server 9.9G、姿态估计 7.1G、tele360 11G 等），**红线不动他人进程**。
- 指令与模板均为共享唯一源，改动影响所有脚本；已产出的产物不回溯（meta 里记录当时 SHA 可区分）。

## 6. 待决策项（留给接手者/用户）

1. **模型选型**：全量剩余 9937 对用 Qwen3-VL-4B（快、偶有指派错）还是 Q4_K_M（准、慢 10 倍）？用户尚未最终拍板——切到 4B 前有"强化左右手指令再验证"的选项。
2. **3 对 FAILED** 如何处理（重跑 / 人工写 / 放弃）。
3. 若用 4B：是否接受"前 31 对 Q4 + 后续 4B"的模型混用（meta 中 `qwen_template_sha256` 相同但模型未显式记录，建议补记 `model` 字段）。
4. 是否在项目侧固化"q4km 全量生产"的标准流程（含 server 运维），避免重复踩坑。

## 7. 相关历史实验（背景）

- 7c.t04 / 7d.t04：握手样本，q4km 带性别 vs 纯指代，验证纯指代合规但握手未成功（根因是遮挡措辞，非指代本身）。
- 7e.t05-06-07-08-13：5 样本 q4km 批量生成图（Qwen-Base 4-ref），一次加载串行生成。
- 20 对试跑：`xiaohongshu/two-man-data/q4km_hand_prompts`（430 对子集，旧 Qwen 模板 fb090103…）。
- 本目录 q4km_prompts_v2：正式全量，统一 V2 模板 a55fced3…。
