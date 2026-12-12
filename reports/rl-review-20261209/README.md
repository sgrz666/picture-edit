# 双人 V9.1.1 FaceID RL 逐 rollout review 拼图

`review/` 目录下按 rollout 一张 review 拼图，共 **138 张**，覆盖 3 个训练段到 update 130。

## 每张图里有什么

上排 4 张条件输入（`源图` = image1、`合并骨架` = image2、`人0骨架` = image3、`人1骨架` = image4，均直接取自该 rollout 的 condition JSON），
下排 8 张生成候选，标 `#序号 ±advantage`，红框 = advantage > 0（组内胜出方向），深蓝框 = 负 advantage。
组头两行：`group i + pair_id`，以及该组 8 图的 identity / binding / hands / pose 均值与 advantage 区间。

## 命名与分段

`s<段号>-u<更新号>.jpg`，例如 `s003-u129.jpg` = 第 3 段第 129 次更新。

| 段 | 张数 | 更新区间 | 备注 |
|---|---|---|---|
| s001 | 69 | 1–69 | 首段 |
| s002 | 54 | 66–119 | 从 update-65 存档续跑，66–68 与 s001 同编号但不同批次 |
| s003 | 15 | 116–130 | 从 update-115 续跑，116–119 与 s002 同编号但不同批次 |

同编号两批可以直接对照，看同一 pair 在两次采样里的差异——目前幅度很小。
缺两张：`segment-002/rollout-000120`（SpatialReward 崩溃时只出 8 张）、`segment-003/rollout-000131`（截取时仍在生成，9 张），都因不足 16 张跳过。

## 复现

脚本 `mk_reviews.py`（本目录、服务器 `review/` 旁、本地 `.workbuddy-ai/tmp/rl-case/`）。
服务器执行：

```
/home/shangguanrz/nihaochen/envs/qwen21/bin/python mk_reviews.py
```

138 张约 7 分钟（瓶颈在读 condition JSON 与解码原图），产物直接写进 `<exp-root>/review/`，已存在的同名文件会被覆盖。
