# 双人 V9.1.1 FaceID RL 全部出图拼接（截至 update 69）

把 `native-v911-xiaohongshu-dual-sft-rl-20261208-v1/rl-direct-v1/output/segment-001` 下
**69 次 Guarded-GDPO 更新的全部 1104 张生成图**按 update 拼成面板，另附 6 页总览与 3 张固定 ODE 验证图。

## 里面有什么

| 路径 | 内容 |
|---|---|
| `overview/overview-01..06.jpg` | 全部出图总览，每页 12 次更新，每行 = 1 次更新（左 8 张 group 0，右 8 张 group 1），红框 = advantage > 0 |
| `panels/update-001..069.jpg` | 单次更新面板：2 组 × 8 张，图上标 `#序号 ±advantage`，组头给该组 16 图均值 identity / binding / hands / pose 与 advantage 区间 |
| `validation/ode-sft.jpg` | 段首 SFT 基线固定 ODE 验证 25 张（对照起点） |
| `validation/ode-000025.jpg` / `ode-000050.jpg` | update 25 / 50 的固定 ODE 验证 25 张 |
| `stats.json` | 每次更新的 16 图均值（identity / binding / hands / pose / layout / spatial_face / spatial_hand）与 pair_id |

面板与总览都在服务器上用 PIL 现拼，脚本 `mk_sheets_remote.py`（本目录、服务器产物目录、本地 `.workbuddy-ai/tmp/rl-case/` 各一份）。
服务器产物目录：`rl-direct-v1/report-contact-sheets-20261209/`。重跑命令：
`/home/shangguanrz/nihaochen/envs/qwen21/bin/python mk_sheets_remote.py`（约 3 分钟，新增 update 后重跑即可增量刷新全部页）。

## 关键数字

1104 张 = 69 次更新 × 2 组 × 8 张，全部来自 `segment-001`（segment-002 于 12-09 11:52 从 update-65 权重续跑，尚在预热，无新图）。

16 图均值（跨 69 次更新）：

| 指标 | 均值 | 最低 | 最高 |
|---|---|---|---|
| identity | 0.6275 | 0.365（U066） | 0.830（U003） |
| binding | 0.7362 | 0.168（U065） | 0.957（U053） |
| hands | 0.5908 | 0.364（U048） | 0.821（U018） |
| pose | 0.9578 | 0.823（U048） | 0.996（U028） |
| layout | 0.9554 | 0.815（U022） | 0.997（U005） |
| spatial_face | 0.3216 | 0.012（U041） | 0.665（U035） |
| spatial_hand | 0.0524 | 0.000（U001） | 0.379（U019） |

## 看的时候注意

1. **每次更新的 16 图均值不能直接横比**。每次采样的是不同 pair（69 次更新共涉及 108 个不同 pair），U066 的 identity 0.365 主要因为抽到难 pair（`pair_018_6a_6ae320ce`、`author3_..._597`），不代表权重退化。要判断趋势只看 `validation/` 里那三张固定 ODE 验证图。
2. **spatial_hand 长期接近 0**：手部空间奖励几乎不给分，多数样本手被脸/道具遮挡或手部像素低于 `--spatial-min-hand-px 36`。这是此前单样本反馈文档里已确认的现象，不是本次新问题。
3. **同一 pair 重复出现**（如 `pair_118_31_6a5484fa`、`pair_034_6a69cd0b`）可以直接上下对照，看 600 步内同一输入的变化幅度——目前看变化很小，与 KL 量级 1e-8 一致。
4. `update 66–68` 的图来自 segment-001 首轮；流水线从 update-65 存档续跑后会重跑这三步，届时会出现第二批同编号图（在 `segment-002/` 下，不覆盖本目录）。
