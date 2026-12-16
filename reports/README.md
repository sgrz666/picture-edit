# reports/ —— 成果报告与交付物导航

`reports/` 存放面向技术评审、课题组汇报与成果交付的正式交付物，包括 Word/PDF 报告、多栏对比面板（Panel）与交互式可视化页面。

---

## 一、报告目录导航总表

| 目录 / 文件 | 报告主题与内容 | 关联实验 / 工具 | 交付形态 |
|---|---|---|---|
| [`native_v5_fixedpair_20261026_v1/`](native_v5_fixedpair_20261026_v1/README.md) | **V5 固定样本实验全景报告**<br>包含 TikTok (0374/0126) 与 Hi4D (0082/0112) 每 30 步过程演变、同输入消融对照与局部 ROI 细节 | `tiktok-fixedpair-v5_20261025_v1`<br>`hi4d-fixedpair-v5_20261025_v1`<br>[`scripts/reports/`](../scripts/reports/README.md) | 单文件 HTML、PDF、`manifest.json` 与原始图片证据包 |
| `qwen_union_controlnet_20261027/` | **Qwen ControlNet Union 控制能力报告**<br>包含 TikTok 8 对样本横向实测、4 臂对比与姿态跟随/身份保持边界分析 | `workflow/runs/tiktok/union-test/`<br>`6.qwen-controlnet union` | 指标表格、对比图板与评估 JSON |
| `architecture/` | **系统架构设计图册**<br>包含端到端多流网络架构图、可编辑 Draw.io、PNG/PDF 与实现证据 | 全仓架构设计 | 矢量图与渲染图 |
| `evaluation/` | **TikTok 与 Hi4D 评测指标库**<br>包含定标测绘、ROI 区域裁切与客观指标明细 | `scripts/eval/` | JSON 指标与对比切片 |
| `legacy_demo_202609/` | **早期阶段性里程碑成果存档**<br>早期 MMDiT 适配器推理图板与演示包 | 早期成果 | 图片与说明 |
| [`rl-rollouts-20261208/`](rl-rollouts-20261208/README.md) | **双人 V9.1.1 FaceID RL 前 7 次更新**<br>112 张（14 组 × 8）Guarded-GDPO 候选，逐组 identity/binding/hands/pose 均值与 advantage 区间 | `native-v911-xiaohongshu-dual-sft-rl-20261208-v1` | 总览 PNG + 7 张更新明细 PNG |
| [`rl-rollouts-all-20261209/`](rl-rollouts-all-20261209/README.md) | **双人 V9.1.1 RL 全部出图（截至 update 69）**<br>69 次更新 × 16 张 = 1104 张候选，6 页总览 + 69 张更新面板 + 3 张固定 ODE 验证 | 同上，`rl-direct-v1/segment-001` | JPG 面板 + `stats.json` |
| [`rl-latest-20261209/`](rl-latest-20261209/README.md) | **update 60–68 出图拼图**<br>9 次更新 × 16 张 = 144 张，含逐次指标表 | 同上 | PNG 总览 + 9 张明细 |
| [`rl-review-20261209/`](rl-review-20261209/README.md) | **逐 rollout review 拼图**<br>138 张，覆盖 3 段到 update 130；上排 4 条件图 + 下排 8 候选 | 同上，3 个训练段 | JPG 拼图 |
| [`rl-review-20261211/`](rl-review-20261211/README.md) | **小红书双人 RL 复盘（12-11 审计）**<br>有效链 130/600 步、2080 张候选；U100 综合分 0.74966，近初始化 0.74995 | 同上，U001–U130 | 13 张总览 + 130 张详图 + 10 张回滚 + 5 张 ODE 对照 |
| [`xhs_q4km_prompt_review.html`](xhs_q4km_prompt_review.html) | **小红书双人 q4km 手部描述评审（20 对中文 A/B）**<br>每对目标图 + 纯指代手部描述 + 完整 Qwen prompt，左右手指派逐条标注 | RL `pairs.jsonl`、`q4km_prompts_v2` | 单文件 HTML，40 张内嵌图 |
| [`xhs_pair001_full_prompt_chain.html`](xhs_pair001_full_prompt_chain.html) | **pair_001 四段 prompt 链路**<br>q4km 指令 → 手部描述 → Qwen 模板 → 生成 prompt | 同上 | 单文件 HTML，2 张内嵌图 |
| [`xhs_vlm_benchmark_compare_zh.html`](xhs_vlm_benchmark_compare_zh.html) | **5 大服务器 VLM 手部描述实测对照**<br>中文译文 + 视觉真值，同图多模型并排 | 同上 | 单文件 HTML，8 张内嵌图 |
| [`xhs_4b_vs_q4km_compare_zh.html`](xhs_4b_vs_q4km_compare_zh.html) · [`xhs_4b_vs_q4km_compare.html`](xhs_4b_vs_q4km_compare.html) | **Qwen3-VL-4B vs Q4_K_M 同图描述对比**<br>3 对样本左右手指派/接触细节/格式核验，中文版含内嵌图、英文版纯文本 | 同上，服务 `18964`/`18985` | 单文件 HTML ×2 |
| [`q4km全量任务交接.md`](q4km全量任务交接.md) | **Q4_K_M 手部描述全量结项与 v2.1 规范**<br>9973/9973 对完成、42 张异常重跑、零缺陷复检；模型纯度 100% Q4_K_M，词数中位数 165 | 同上，远端数据盘 | Markdown 结项文档（v2.1） |
| [`xhs_q4km_prompt_geometry_conflict_audit.html`](xhs_q4km_prompt_geometry_conflict_audit.html) | **Q4 提示词 vs 目标骨架几何冲突全量目检**<br>严格几何初筛 159 对/83 张唯一目标图（1.7–1.8%），高置信 38 张；按来源聚集（author3 视频线 5–6.5%），含 72 张冲突图的目标照片+SDPose 骨架对照与逐条证据 | 同上，`q4km_prompts_v2` + `geometry/skeleton/sdpose_2d_kp` | 单文件 HTML，144 张内嵌 webp |
| [`group_semantic_reward_rollout_20261214.html`](group_semantic_reward_rollout_20261214.html) | **Group Semantic Reward Agent 单样本全回路验收看板（Pair 1351）**<br>GPU2 上 8 候选组 reward/advantage、缺陷与 ODE 评测面板 | `configs/semantic_feedback_rl_group_reward.yaml`<br>`judge/group_reward/` | 单文件 HTML，21 张内嵌 webp |
| [`group_semantic_reward_pair1344_20261214.html`](group_semantic_reward_pair1344_20261214.html) | **Group Semantic Reward 第二组冻结盲评与深度 Reward 审计看板（Pair 1344）**<br>原生 720×960 导出与 736×960 画布 BBox 投影、9 维排序、全局优势错配、0.03/0.05 门槛对照与工作区审计 | `score-rollout`（`optimizer_steps=0`）<br>`experiments/group-semantic-reward-rollout-20261214/scripts/build_pair_review.py` | 自包含原生分辨率单文件 HTML |
| [`html_digest_20261201_20261215.html`](html_digest_20261201_20261215.html) | **近两周本地 HTML 汇报梳理与飞书 12.20 对齐导航**<br>按日期汇总 12-01～12-15 的评审看板与实验报告，逐条给出本地路径与对齐要点 | 上方各报告 + `experiments/semantic-feedback-flow-rl/report/review/` 等 | 单文件导航 HTML（44 条内链，8 个本地报告链接全部有效） |

---

## 二、报告构建与生成工具链

所有报告的生成均基于只读审计，不修改已有实验权重与图片：
- 导出只读证据包：[`scripts/reports/export_qwen21_fixedpair_report.py`](../scripts/reports/export_qwen21_fixedpair_report.py)
- 构建单文件 HTML 视觉报告：[`scripts/reports/build_qwen21_fixedpair_visual_report.py`](../scripts/reports/build_qwen21_fixedpair_visual_report.py)
- 离线无头浏览器导出 PDF：[`scripts/reports/render_qwen21_fixedpair_report.cjs`](../scripts/reports/render_qwen21_fixedpair_report.cjs)

---

## 三、远端外部数据盘产物落点

大体积高分辨率证据图与全量评测切片持久化于数据盘：
- TikTok 报告落点：`/data/shangguanrz/pic-edit-experiments/qwen21_full_native_v1/tiktok-fixedpair-v5_20261025_v1/report/`
- Hi4D 报告落点：`/data/shangguanrz/pic-edit-experiments/qwen21_hi4d_dual/hi4d-fixedpair-v5_20261025_v1/report/`
