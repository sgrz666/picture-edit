# interhand-pose-pair-preview-20261128

## 实验目的

验证 InterHand2.6M 5fps 子集能否为 Contact Hand Adapter 凑出
`A(源帧图) + prompt + B 的官方投影 pose → B(GT 原图)` 训练对,
并渲染可视化条带核对投影对齐与左右手关节块约定。本目录是预览探针,不含训练产物。

## 里面有什么

- `scripts/render_pair_preview.py` — 独立扫描/渲染脚本(不 import 仓库包;
  投影数学逐行照搬 `src/pose_control/contact_hand_adapter/interhand.py` 的
  `Camera`/`JOINT_ORDER`,防服务器 checkout 漂移影响结论)。
  `--scan` 全量流式扫描三个 split 的 data.json 统计配对容量;`--capture N --samples K` 渲染条带。
- `output/images/` — 10 张三联条带:A(源帧)| B(GT 目标帧)| B+官方 3D 投影骨架
  (绿=左手,橙=右手),来自 Capture0 / Capture2 的 `0389_dh_nontouchROM` 序列。
- `output/stats_scan.json` — 全量配对容量统计;`output/stats_render_cap{0,2}_train.json` — 渲染样例明细。
- `logs/` — 运行日志。

## 关键结论(2026-11-28 实测)

- 图像:train 1,361,062 / val 380,125 / test 849,160,共 2,590,347 张,与官方 5fps 数量一致;
  下载分片 44/44 md5 全过(见 `datasets/hand/InterHand2.6M/images_5fps/download.log`)。
- 有效标注帧(hand_type_valid):train 1,056,883(27 captures)/ val 349,462 / test 755,421。
- (序列, 相机, 手型) 分组:train 199,568 / val 1,529 / test 47,481。
- 帧间隔窗 12–180 原生帧(0.4–6 s)内的原始配对容量(未过运动门):
  train 4,880,790 / val 8,990,358 / test 18,358,687,合计 **32.2M**。
  `prepare_interhand_contact_hand_adapter.py` 的 `select_pairs` 每源帧取首个合格目标,
  实际 manifest 产出量级 ≈ 通过运动门(in-view + RMS≥8px)的帧数,需正式跑一次确认。
- 手型分布(train):interacting 673,514(63.7%)/ left 344,505 / right 343,043。
- **左右手关节块约定已在数据中实证**:hand_type="right" → 42 维关节 0–20 块有效,
  "left" → 21–41 块有效,与 `interhand.py` 的 `JOINT_ORDER`(slot0=+21 块)一致;
  10 张条带投影全部落在手部区域,对齐通过。
- 官方 `*_data.json` 标注**没有 2D keypoints 字段**(仅 bbox/joint_valid/hand_type),
  2D 条件只能由 `*_joint_3d.json` world_coord 经相机标定投影得到——
  `interhand.py::frame_condition` 的做法是该数据下唯一可行口径。
- 运动门观察:最长最静态的 ROM 组 26 个候选对中 20 个 RMS<8px 被拒;静态拉伸段会被自动剪掉。

## 与其他实验的关系

- 上游:`/data/shangguanrz/datasets/hand/InterHand2.6M`(2026-11-28 下载+解压完成)。
- 服务对象:`scripts/data/prepare_interhand_contact_hand_adapter.py` 与
  `src/pose_control/contact_hand_adapter/`(条带第三格即该 pipeline 的 condition 口径)。
- 不取代任何实验;后续正式导出对清单时以 prepare 脚本的 manifest/audit 为准。
