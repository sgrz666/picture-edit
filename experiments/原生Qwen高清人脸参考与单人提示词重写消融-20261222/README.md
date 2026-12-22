# 原生 Qwen 高清人脸参考与单人提示词重写消融实验（2026-12-22）

## 1. 实验目的

验证“**原生 Qwen-Image-2.1 原图分辨率 + A 高清人脸参考（身份） + SDPose（身体姿态） + Q4_K_M 动态动作重写（手部动作、表情、视线、眼开合）**”四者协同，能否在零训练、零 Adapter、零局部重绘下同时解决身份保持、源表情复制、闭眼惯性与手部细节问题。

当前进度：**已完成 Stage 0（`val_16` 全部 16 对的 R1 整图重写与 R2 局部 ROI 增强重写，共 32 条提示词生成与逐图像素盲审），已暂停批量出图等待 Mentor 审阅。**

---

## 2. 目录内容

- `data/`
  - `model_lock.json`：锁定 `Qwen-Image-2.1`（`ee172712...`）、`Qwen-Image-2.1-PE-MTP-Q4_K_M`（GGUF `7219bf4f...` / mmproj `2589e258...`）、官方 `llama-server b11617-cuda12.8` 参数、`SDPose-Wholebody + YOLO11x` 与 5 份模板 SHA256。
  - `manifest.json` / `samples.json`：`val_16` 16 对样本（标注 `pilot8 + 1238` 9 对 Stage 1 重点）、Target B 面部/双手 ROI 元数据、单人 SDPose 几何事实，以及可直接复用的历史基线核验清单（`P0/P2/P4` 各 16/16 就绪）。
- `prompts/`
  - `单人重写指令_中文.txt`、`单人重写指令_英文.txt`、`单人重写指令_R2局部增强_英文.txt`（单人专用，未触动双人模板）。
  - `双图生成模板.txt`、`三图生成模板.txt`、`通用动作补全句_T对照.txt`（分离固定模板与动态描述）。
  - `R1_整图重写/<pair_id>/` 与 `R2_局部增强重写/<pair_id>/`：各自包含 `action_description.txt`、`gen_prompt_2ref.txt`、`gen_prompt_3ref.txt`、`prompt_meta.json`。
- `scripts/`
  - `run_stage0_q4km.py`：Stage 0 ROI 裁剪、单人 SDPose 几何校验、Q4_K_M 服务拉起与 R1/R2 批量重写脚本。
  - `build_stage0_review.py`：离线交互审阅页面生成脚本。
- `report/`
  - [01_提示词重写质量审阅.html](report/01_提示词重写质量审阅.html)：Stage 0 离线交互审阅页（含 Target 原图、面部 ROI、双手 ROI、R1/R2 英文原文与中文译文、门禁标签及逐图盲审结论，0 死链）。
  - [00_Stage0_提示词重写审阅总结.md](report/00_Stage0_提示词重写审阅总结.md)：Stage 0 定量/像素审计总结与进入 Stage 1 前的 4 项修补建议。
  - `stage0_prompt_audit.json`：32 条中文译文与 16 对像素审计结构化记录。
- `output/rois/`：16 对 Target B 预览图、面部 ROI 与可见手部 ROI（本地离线查看与服务器 `/data/shangguanrz/pic-edit-experiments/one/原生Qwen高清人脸参考与单人提示词重写消融-20261222/output/rois/` 均保留；图片不提交 Git）。

---

## 3. Stage 0 关键结论

1. **自动化通过与效率**：R1 `16/16` 通过（均 `147.4` 词，`3.39s`/条），R2 `16/16` 通过（均 `146.3` 词，`5.99s`/条；SDPose 几何门禁在 `pair_1122` 上成功拦截 4 次手碰脸幻觉并自愈）。
2. **逐图像素盲审（16 对）**：`R2 优于 R1` 4 对（`342, 1122, 469, 1238`）、`R1 优于 R2` 4 对（`079, 845, 293, 489`）、持平 1 对（`228`）、双方各有瑕疵 7 对。
3. **验证通过的核心能力**：眼态识别 **16/16 准确**，精准命中上一轮闭眼/眨眼三大硬痛点（`518` 睁眼、`845` 睁眼下视、`1238` 双眼睁开垂眸）；清晰手部特写下 R2 显著提升精细手指与接触描述（`1238`、`469`、`342`）。
4. **Stage 1 前需决策的 4 项硬问题**：① PE-I2I 末尾冒号/破折号列举句导致 Target B 服装/背景泄露（`518/1247/1290 R1` 达 5–10 项，`079 R2` 泄白裤/红绳，`228/469 R2` 泄 `close-up crops`）；② `pair_845` SDPose 仅 11 点误裁肩发导致 R2 幻觉“双手捧花”；③ 解剖左右手/腿混淆（`293 R2`、`1290 R1/R2`、`349 R1`）；④ 闭唇笑“露齿幻觉”（`847/897`）与 R2 局部裁剪导致 3 例俯仰翻转（`079/349/1290`）。详见 [00_Stage0_提示词重写审阅总结.md](report/00_Stage0_提示词重写审阅总结.md)。

---

## 4. 与其他实验的关系

- **上游**：
  - `experiments/原生Qwen高分辨率姿态编辑与人脸身份保持-20261221/`：提供原图分辨率基线结论与 `val_16` 样本。
  - `experiments/原生Qwen原图分辨率人脸参考与局部重绘消融-20261222/`：提供可直接复用的 `P0 (A0)`、`P2 (A4)`、`P4 (A5)` 16/16 历史生成产物与 SDPose 真值缓存。
- **下游**：待 Mentor 审阅 Stage 0 页面并拍板是否先修补上述 4 项规则后，再启动 Stage 1（`pilot8 + 1238` 9 对先导生成）、Stage 2（`val_16` + 多 Seed）与 Stage 3（独立 48 对验证）。

## 5. Stage 0 复核与替代模型对照

[逐图对照与复核稿](report/02_单人动作读图复核.html) 读取同目录实验的 55 张本地目标图与裁图。原记录中 897 的“闭唇”标注有误，面部裁图可见上排牙齿。保留旧记录以便核对。

用同一批 16 张目标原图测 PE 和 Glimmer，另给 PE 单独看脸、只问表情。结构化问答取消最低词数，模型输出见 report/pe.jsonl、glimmer.jsonl、face.jsonl。露齿与本次目视复核一致的分别有 13、15、16 张。只看脸时 847、1122、349 仍被判为嘴唇微张。Glimmer 在 847 把前景另一人的手也写进来。这里的复核由 Codex 看图完成，未作独立人工盲评。三组平均单次请求耗时分别为 2.85、10.34、1.21 秒，不含启动，服务版本、视觉预算和推理参数不同。

[复核稿](prompts/reviewed_actions.jsonl) 逐行按 pair_id 读取，action 是单独动作，prompt_2ref 和 prompt_3ref 已拼入原模板。仅用于 val_16 的单独对照，不能算作模型自动重写。未启动生图或替换生产模型。原脚本和 R1/R2 均未改动。

在服务器实验根目录用 qwen21 环境运行。每次换新的输出文件名。PE 路径与 SHA 沿用 data/model_lock.json。对照服务的模型别名为 glimmer，使用 /data/shangguanrz/models/Muse-Glimmer-1.5-30B-Q8_0/，GGUF SHA256 为 96a42f913739867535d7d8ee2037ac74f7d2d8d858f08da9afb511af79459af5，mmproj 为 c4710bf65bd1434e801932207a8912944b0b00153c748949fd76b266f7e5eb48。现有本机服务端口 18302，视觉上限 4096。首次 256 token 测试连续 5 条截断，改用 low 和 2048 后完成 16 条，统计只用完整复测。

~~~sh
python scripts/probe_actions.py pe --gpu 0 --out pe_new.jsonl
python scripts/probe_actions.py pe --gpu 0 --face-only --out face_new.jsonl
python scripts/probe_actions.py glimmer --port 18302 --out glimmer_new.jsonl
~~~

本地运行 python scripts/review_actions.py 校验原图记录 SHA、裁图 SHA、完成状态和样本覆盖并重建页面。python scripts/check_actions.py 读取已交付的 Glimmer 整图和 PE 面部结果，输出 [待复核列表](report/review_queue.json) 对应的 JSON。两路冲突的表情字段暂不采纳，手部词汇与人数风险只作初筛。没有标记的样本也需核对主体归属与 SDPose 几何。该诊断脚本不直接向生成器写入提示词。
