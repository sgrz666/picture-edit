# 单人 Q4_K_M 局部动作提示词重写与几何辅助识别实验（2026-12-22）

## 1. 实验目的

在共用**单一 `Qwen-Image-2.1-PE-MTP-Q4_K_M`（9B）模型实例**的前提下，验证“SDPose 几何信息 + 面部/手部局部 ROI 分任务识别 + 自然语言/结构化格式对照 + 按需路由与确定性提示词编译”能否以低显存、低延迟逼近或超越 Glimmer 30B（Q8_0）的动作描述质量。

本轮严格仅执行 **Stage 0（ROI 裁剪与质量审计）与 Stage 1（`val_16` 全量消融）**，不启动 Qwen 生图，不训练模型，不修改正式生产流程。

---

## 2. 目录内容

- `data/`
  - `model_lock.json`：锁定 Q4_K_M（GGUF `7219bf4f...` / mmproj `2589e258...`）、Glimmer 30B Q8_0（GGUF `96a42f91...` / mmproj `c4710bf6...`）与 SDPose-Wholebody + YOLO11x 资产。
  - `samples.json` / `stage0_rois_geom.json`：`val_16` 16 对样本元数据、F1/F2/H1/H2/H3 ROI 尺寸与越界记录、7 项手部质量检查指标、SDPose 2D 几何事实及 Q4 按需路由计划。
  - `gt_val16.json`：基于全分辨率 F1/F2/H1/H2/H3 逐图像素核验锁定的 16 对视觉真值（含 10 个重点审计样本）。
- `prompts/`：运行时英文指令模板（`face_nl_en.txt`、`hand_single_nl_en.txt`、`hand_interaction_nl_en.txt`、`face_json_en.txt`、`face_f5_json_en.txt`、`hand_json_en.txt`）与 JSON Schema（`face_schema.json`、`hand_schema.json`）。
- `scripts/`
  - `stage0_rois_and_geom.py`：服务器端 Stage 0 原图分辨率局部裁剪、7 项手部质量检查、SDPose 几何提取与叠图渲染。
  - `stage1_run_ablation.py`：单实例 Q4_K_M Group 1（F0–F5）与 Group 2（H0–H5）消融运行脚本。
  - `stage1_part2_pipeline_and_sweep.py`：基于 Group 1/2 实测最优组合运行 Group 3（Q2–Q4、同卡独立 Glimmer 30B 局部对照 G1）与 `--image-min-tokens`（1024/512/256）视觉预算扫频。
  - `stage1_evaluate.py` / `build_all_pages.py`：定量评测、错误归类与 7 个离线可视化审阅页构建脚本（含全量 0 死链校验）。
- `output/`
  - `results/`：`face_F0_F5.json`、`hand_H0_H5.json`、`pipeline_Q0_Q4_G0_G1.json`、`runtime_cost_main.json`、`token_budget_sweep.json`。
  - `eval/`：`eval_summary.json`、`blind_review_key.json` 与 264 条忠实中文译文（`zh_reused_q0_q1.json`、`zh_part1.json`、`zh_part2.json`）。
  - `rois/`：本地与服务器 `/data/shangguanrz/pic-edit-experiments/one/单人Q4_K_M局部动作提示词重写与几何辅助识别-20261222/output/rois/` 保留全部裁剪图（图片不进 Git）。
- `report/`
  - [00_Stage0_Stage1_实验报告.md](report/00_Stage0_Stage1_实验报告.md)：完整定量报告并逐条回答 Mentor 10 项核心问题。
  - 7 个离线可视化页：[01_局部裁剪质量审阅.html](report/01_局部裁剪质量审阅.html)、[02_面部动作识别对照.html](report/02_面部动作识别对照.html)、[03_手部动作识别对照.html](report/03_手部动作识别对照.html)、[04_完整提示词重写对照.html](report/04_完整提示词重写对照.html)、[05_错误案例分析.html](report/05_错误案例分析.html)、[06_推理成本对照.html](report/06_推理成本对照.html)、[07_随机盲评.html](report/07_随机盲评.html)。

---

## 3. 关键结论（`val_16`，RTX 6000D GPU 0 实测）

1. **面部与手部的最优输出格式截然相反（混合架构胜出）**：
   - **面部**：`F4`（1.8× 完整头部 ROI + 11 字段结构化 JSON）在露齿、嘴唇、眼态、表情、头朝向、俯仰 6 项核心指标全部取得 **16/16 (100%)**（`unknown=0%`，均值 `3.70s`），全面超越整图 `F0`（露齿 13/16）、自然语言 `F1/F2`（1122 仍误判露齿）及双图 `F5`（11/16 闭唇样本退化为 `teeth=unknown`）。唯一待修补项为 `gaze` 偏离 `camera`。
   - **手部**：短自然语言（`H5_nl` 2.2× + 几何、`H4` H3 交互）压倒性击败 9 字段手部 JSON（`H3/H5_json` 出现严重枚举塌缩，12 次错填 `contact="forehead"`，手势跌至 65.4%–73.1%）。`H5_nl` 取得可见手势 **26/26 (100%)**、掌向 **26/26 (100%)**、遮挡手零幻觉 **6/6 (100%)**、`H4` 交互 **8/8 (100%)**。
2. **Stage 0 七项手部质量检查有效拦截伪框而不丢真遮挡**：精准剔除 `845 H2`（11 点/28px 落肩发）与 `1290 H1`（6 点/17px/腕隙 2.06T 塌缩重复框），并保留 `518 H1`（14 点/123px 袖口遮挡手）并入 `H3=both_hands_face`。
3. **Q4 按需局部重写与 Glimmer 30B 公平对照**：`Q4` 平均仅 `2.56` 次调用/对，端到端 **13.42s**（P95 `16.72s`，单卡 **37.3 GPU-h/万对**，3× SHA 缓存下 **12.4 GPU-h/万对**），常驻显存 **8.15 GB**（峰值 9.85 GB），露齿/嘴唇均 **16/16**，解剖左右与外貌泄露均 **0/16**，并自动将 4/16 含旁人/伪框样本标入离线复核队列。同等局部输入下 `G1`（Glimmer 30B）耗时 **48.95s**（慢 3.65×）、常驻显存 **31.58 GB**（高 3.87×），且在 11 字段面部 JSON 上出现 **41.5% 过度保守 `unknown`**，但在手部自然语言上做到 **0/16 穿搭/背景泄露**（Q4 为 7/16）。
4. **视觉 Token 预算扫频证实 `1024 → 512/256` 零掉点省算力**：小尺寸局部 ROI 降至 `--image-min-tokens 512` 后，面部 5 项核心指标仍全部 **16/16**，Prompt Tokens 降 **40%**、视觉编码降 **33%**、峰值显存从 `9.85 GB` 降至 **`8.27 GB`**；耗时拆解显示文本解码占单次请求 75%–84%（~2.6s），后续收紧手部输出长度可进一步提速。

---

## 4. 与其他实验的关系

- **上游**：复用 `experiments/原生Qwen高清人脸参考与单人提示词重写消融-20261222/` 的 `val_16` 样本锁定、经 SHA256 核验的历史基线（`Q0=R1`、`Q1=R2`、`F0/H0=pe.jsonl`、`G0=glimmer.jsonl`）及 `experiments/原生Qwen原图分辨率人脸参考与局部重绘消融-20261222/` 的官方 SDPose 134 槽位基准。
- **下游**：待 Mentor 审阅本目录 `report/` 全部 7 个页面（含随机盲评）并拍板 `gaze="camera"` 修补与 `--image-min-tokens 512` 预算后，锁定方案推进 Stage 2（独立 48 对验证）。
