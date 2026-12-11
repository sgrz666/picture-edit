# 小红书双人 V9.1.1 RL 训练复盘

核对截止为 **2026-12-11 04:03 美东时间**。这几天的直接 RL 有效训练链保留 **130／600 步**，共 **2,080 张候选图**。第 3 段曾完成 U133，随后因 SpatialReward 输出无法解析而从 U130 恢复。第 4 段日志停在加载 Policy，截止时未找到训练进程。状态文件仍显示 `training`。

固定 25 对 ODE 验证中，U50、U100、U125 通过。U100 的综合分 **0.74966**，最接近初始化 **0.74995**。U125 为 **0.74810**。U25 和 U75 在同一对上触发人数门禁。独立 test 25 对尚无结果。30/30 的比较来自固定候选离线重算。

## 打开 review 图

| 范围 | 总览 | 范围 | 总览 |
|---|---|---|---|
| U001–010 | [打开](overview/u001-u010.jpg) | U071–080 | [打开](overview/u071-u080.jpg) |
| U011–020 | [打开](overview/u011-u020.jpg) | U081–090 | [打开](overview/u081-u090.jpg) |
| U021–030 | [打开](overview/u021-u030.jpg) | U091–100 | [打开](overview/u091-u100.jpg) |
| U031–040 | [打开](overview/u031-u040.jpg) | U101–110 | [打开](overview/u101-u110.jpg) |
| U041–050 | [打开](overview/u041-u050.jpg) | U111–120 | [打开](overview/u111-u120.jpg) |
| U051–060 | [打开](overview/u051-u060.jpg) | U121–130 | [打开](overview/u121-u130.jpg) |
| U061–070 | [打开](overview/u061-u070.jpg) | | |

- `details/` 有 **130 张逐步详图**。每张图有两个样本组、各自的 4Ref 输入、16 张候选、原始 advantage 和身份、Hands42、手部 VLM 分。可先看 [U020](details/u020-segment-001.jpg)、[U098](details/u098-segment-002.jpg)、[U100](details/u100-segment-002.jpg) 和 [U130](details/u130-segment-003.jpg)。
- `rolled-back/` 有 **10 张回滚批次详图**，覆盖第 1 段 U066–068、第 2 段 U116–119 与第 3 段 U131–133。共 160 张候选，独立于上面的 2,080 张。
- `ode/` 有 **5 张固定条件对照图**。每张放 5 对，横向对照初始化、U25、U50、U75、U100、U125。可打开 [第 1–5 对](ode/pairs-01-05.jpg)、[第 6–10 对](ode/pairs-06-10.jpg)、[第 11–15 对](ode/pairs-11-15.jpg)、[第 16–20 对](ode/pairs-16-20.jpg) 或 [第 21–25 对](ode/pairs-21-25.jpg)。

## U100 单组报告

选取第 2 段 U100 第 0 组。候选 #0 有可见的畸形手部，原优势为 **−0.648**。只提高相对手部 VLM 权重后为 **−0.831**，完整 30/30 配方为 **+0.405**，相同配方加定位可靠的严重坏手零分规则后为 **−0.199**。

[打开 Word 报告](双人强化学习_U100单组复盘_20261211.docx) · [条件](case/conditions.jpg) · [八张候选](case/candidates.jpg) · [人物 0 右手对照](case/right-hands.jpg)

## 怎么核查与复现

`evidence.json` 记录起点和 U130 SHA、五个固定 ODE 检查点与初始化得分、原奖励配比和 U100 逐候选得分。服务器原始运行目录为 `/data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/native-v911-xiaohongshu-dual-sft-rl-20261208-v1/rl-direct-v1`。单组的原始数据在其 `output/segment-002/rollout-000100/`。分别打开 `rollout.json` 和 `replay.json` 可以核对候选种子、奖励和更新记录。

在服务器用 Qwen21 环境运行本目录的 `scripts/build_review.py RUN NEW_OUTPUT --cutoff 2026-12-11T09:03:12Z`。它按续跑父权重去重，校验固定验证的 pair、seed、条件 SHA 和图像 SHA，并用原 Guarded-GDPO 精确重算已保存的 advantage。下载新目录后，可执行 `python scripts/build_docx.py REVIEW_DIR NEW_DOCX` 生成同口径报告。
