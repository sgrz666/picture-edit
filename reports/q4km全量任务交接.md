# 小红书双人 RL 数据集 Q4_K_M 手部描述全量任务结项与规则（v2.1）

> 状态截至 2026-12-14。**9,973 / 9,973 对全量生成、离线二次清洗、42 张异常目标重跑与最终零缺陷复检已全部完成**，空闲 `18985` 服务已停止释放 GPU1 资源。

## 1. 任务目标与最终交付状态

对 `/data/shangguanrz/datasets/xiaohognshu(two-rl)/pairs/pairs.jsonl` 的全部 **9,973 对**（覆盖 **4,770 张唯一目标 B 图** / 1,004 个 `note_id`）生成纯空间指代手部交互提示词文本（**不生图**，不动 `pairs.jsonl` 与 `frames/`）：

| 验收指标 | 最终实测（2026-12-14） |
|---|---:|
| 总对数 / 已产出 `generation_prompt.txt` | **9,973 / 9,973**（缺失 `0`） |
| `FAILED.txt` / 未替换占位符 / 多行 | **`0` / `0` / `0`** |
| v2.1 门禁不合格数（性别词 / 段内思考泄漏 / 非英文字符 / 截断 / 引号未闭合 / 复读） | **`0`** |
| 残留 PE-I2I 套话 / 字幕水印保持句 | **`0`** |
| 模型纯度 | 100% Q4_K_M（9,956 新版 + 17 早期 Q4_K_M，**0 条 4B 残留**；原 5 对 4B 已归档至 `archive_4b_pair032_036/`） |
| 手部描述词数分布（全部 9,973 对） | `min=63`, `p5=127`, **`median=165`**, `p95=207`, `max=240` |
| 全量单进程实耗时长 | **291.16 分钟（4.85 小时）** + 收尾清洗/重跑 ~7 分钟 |

## 2. 关键路径与资产

| 项 | 路径 / 值 |
|---|---|
| 数据集根 | `/data/shangguanrz/datasets/xiaohognshu(two-rl)` |
| 产物根 | `q4km_prompts_v2/results/<pair_id>/prompt/{hand_description.txt, generation_prompt.txt, prompt_meta.json}` |
| 主脚本（v2.1 标准版） | `q4km_prompts_v2/scripts/xhs_full_v2.py`（旧版备份 `xhs_full_v2.py.bak_20261213`） |
| 审计/清洗/重跑脚本 | `q4km_prompts_v2/scripts/repair_prompts_v21.py`（支持 `--dry-run` / `--apply`） |
| 历史 4B 归档 | `q4km_prompts_v2/archive_4b_pair032_036/`（原 `pair_032–036` 备份，现主目录已全部重写为 Q4_K_M） |
| 共享指令 / V2 模板 | `/data/shangguanrz/pic-edit-experiments/two/workflow-v2/prompts/{q4km_hand_instruction.txt, qwen_template.txt}` |
| 运行日志 | `q4km_prompts_v2/logs/{full_run_q4_opt.log, server_q4_opt_18985.log, repair_v21.log}` |
| 本地多模型对照页 | `D:\codeplus\pictureedit\reports\xhs_vlm_benchmark_compare_zh.html`（8 图 × 8 配置中英对照 + 视觉真值） |
| 远端新下官方模型 | `/data/shangguanrz/pic-edit-models/Qwen3-VL-8B-Instruct-GGUF/`（`Q8_0` + `mmproj-F16`，SHA256 已验） |

## 3. 多模型同图实测结论（8 张基准图 vs 人工级逐手视觉真值）

| 模型 / 配置 | 视觉真值均分（/5.0） | 满分图数 | 单图速度 | 结论 |
|---|---:|---:|---:|---|
| **Q4_K_M 优化版**（GPU mmproj + 1024 + 关思考 + `stop=["\n"]`） | **4.38** 🥇 | 5 / 8 | ~2.1–2.3 s | **全量采用**；唯一攻克 `pair_031` 90° 侧身、`pair_006` 袖口藏手、`pair_155` 无接触与 `author8` 双人背藏手 |
| **MiniCPM-o-4.5 (BF16)** | 3.50 🥈 | 2 / 8 | 7.11 s (bs=1) | 格式干净、`author3` 双爱心准，但 `pair_006`/`031`/`1548` 左右手错 |
| **Qwen3-VL-8B-Instruct 官方版 (Q8_0 + 1024)** | 3.00 | 2 / 8 | 2.69 s | 略优于 2.1 `text_encoder` (2.81)，但 `pair_002` 自相矛盾、`pair_006/031/1548` 左右手错 |
| **Qwen2.5-VL-7B (BF16)** | 2.06 | 0 / 8 | 1.90 s (bs=4) | 漏牵手、严重幻觉，淘汰 |
| **Qwen3-VL-4B-Q8 (`18964`)** | 1.69 ❌ | 0 / 8 | 1.73 s | **禁用**：`pair_001/002/031` 均出现同一只手既悬空又被握住的物理矛盾 |

## 4. 后续重写必守规则（v2.1，已同步写入 `AGENTS.md` §7）

1. **服务端启动参数**（缺一不可）：
   ```bash
   CUDA_VISIBLE_DEVICES=1 \
   LD_LIBRARY_PATH=/data/shangguanrz/tools/llama-cpp/b11617-cuda12.8/llama-b11617:/data/shangguanrz/tools/llama-cpp/b11617-cuda12.8/cudart-llama-b11617-bin-ubuntu-cuda-12.8-x64:$LD_LIBRARY_PATH \
   nohup /data/shangguanrz/tools/llama-cpp/b11617-cuda12.8/llama-b11617/llama-server \
     -m /data/shangguanrz/pic-edit-models/Qwen-Image-2.1-PE-MTP-Q4_K_M/qwen3.5_9b_qwen_image_2.1_pe_i2i.mtp.Q4_K_M.gguf \
     --mmproj /data/shangguanrz/pic-edit-models/Qwen-Image-2.1-PE-MTP-Q4_K_M/qwen3.5_9b_qwen_image_2.1_pe_i2i.mmproj.bf16.gguf \
     --mmproj-offload -ngl 99 -c 8192 --parallel 1 -fa on \
     --image-min-tokens 1024 --host 127.0.0.1 --port 18985 \
     --no-context-shift --spec-type draft-mtp --spec-draft-n-max 2 \
     --reasoning off --reasoning-format deepseek --no-webui \
     > logs/server_q4_opt_18985.log 2>&1 </dev/null &
   ```
   - **禁止 `--no-mmproj-offload`**（此前放 CPU 空耗 7–8 s/图且占满 CPU）；
   - **必加 `--image-min-tokens 1024`**（低分辨率图定位精度大幅提升）；
   - **必加 `--reasoning off --reasoning-format deepseek`**，且请求体必传 `chat_template_kwargs={"enable_thinking": False}`。
2. **请求体与防坑**：
   - **必传 `stop: ["\n"]`**（截断首段结束后的 4000 词自我复盘）、`max_tokens: 340`、`repeat_penalty: 1.05`、重试温度递进 `[0.2, 0.35, 0.5, 0.65, 0.8]`；
   - **禁止在 system prompt 写否定词示例**（如 `"Do not alter / Preserve background"`），否则 Q4_K_M 会在尾部原样复读并循环；直接发送共享 `q4km_hand_instruction.txt` 原文即可。
3. **v2.1 强制门禁与清洗**（已内置在 `xhs_full_v2.py` 与 `repair_prompts_v21.py`）：
   - **按 `target_rgb_path` 目标 B 图去重缓存**（9,973 → 4,770 唯一图，立省 52.2% 推理且保证同 B 图描述一致）；
   - **套话与字幕清洗**：自动剥离 `Keep/Preserve/Do not alter/Do not describe` 等非手部保持句，以及 `The bottom caption/subtitle/text/watermark "..." remains unchanged.` 类画面文字保持句；
   - **6 项硬拒重跑门禁**：扩展性别/年龄词零命中、段内思考/字数元文本零命中（`wait`/`let me`/`re-examine`/`(XX words)` 等）、非英文字符零命中（CJK/韩文/日文）、句尾标点与引号闭合、无 8-gram 复读、清洗后词数 `50–240`；
   - **原子落盘 + 溯源元信息**：`.tmp` → `os.replace`，连续 10 次 HTTP 错误自动熔断，`prompt_meta.json` 显式记录 `model`、`inference_mode`、`raw_words`、`boilerplate_stripped`、`cache_hit` 与 `reused_from_pair_id`。
4. **收尾检查命令**（复跑或接新数据集后必跑）：
   ```bash
   # 只读巡检（应输出 offline=0, regen=0）
   /home/shangguanrz/nihaochen/envs/qwen21/bin/python -u \
     "/data/shangguanrz/datasets/xiaohognshu(two-rl)/q4km_prompts_v2/scripts/repair_prompts_v21.py" --port 18985
   ```
