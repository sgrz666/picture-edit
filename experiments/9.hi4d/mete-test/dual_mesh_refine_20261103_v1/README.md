# MultiHMR + Sapiens2 双人联合精修

本实验在 Hi4D 冻结的 127 张双人帧上验证：仅用 RGB、真实相机内参和模型预测，能否在可见点投影与双人相对位置不退化的前提下减少真实网格穿透。GT 只进入独立评测，不参与选人、损失或迭代接受。

`scripts/freeze_inputs.py` 是原始含 GT request 的输入边界，只导出白名单 `data/fit_records.json`；selector 和 refiner 不读取原始 GT request。`scripts/common.py` 固定 body-12、投影、哈希与独占 JSON 写入；`body.py` 重建 MultiHMR 的 SMPL-X；`select_candidates.py` 生成四臂共享的两人选择；`collision.py` 提供 Warp 有符号查询和 Torch 半隐式穿透项；`refine.py` 跑四臂并逐帧回退；`evaluate.py` 独立读取 GT、做演员组 bootstrap；`visualize.py` 生成双色网格前后对照。

大产物位于 `/data/shangguanrz/pic-edit-experiments/mete-test/dual_mesh_refine_20261103_v1/`。原始 predictions、Sapiens2 缓存和旧报告均只读。所有帧以 127 为状态分母；不足两名可靠不同候选时明确失败，不复制人体。穿透指标是顶点—网格近似，不等同于三角面相交体积或服装级碰撞。

先运行 `python -m pytest tests -q`，再在远端运行 Warp/CUDA 测试。train 仅用于筛选，val 仅用于选择配置，test 冻结后只跑一次。最终是否可接生产由穿透改善、二维/三维非劣效、覆盖率和全部反向探针共同决定。

## 输入重建校准（2026-11-03）

冻结 pkl 漏存 MultiHMR 预测的 `expression`，且原始输出经过 autocast。`body.py:InputReconstructor` 使用原始 M2 SMPL_Layer，从冻结 `v3d` 反解并冻结 expression；投影必须按“模型分辨率投影→逆仿射回原图”的原路径验收，不能直接用原图 K 冒充同一数值路径。样本 `809de42848f7edd5` 实测 硬门是 body-12 三维 `<1e-4 m` 和 body-12 按原模型空间逆仿射投影 `<0.25 px`。首个 train 帧两个候选的 body-12 投影误差均为 0；完整网格/全 127 关节残差仍包含眼睛、嘴和手指等非 body-12 部位的 autocast 输入精度误差（实测最大 `0.977 mm / 0.476 px`），全部作为输入精度记录。train/val 101 帧、202 个入选候选的校准结果为 body-12 p100 `0.0009765625 m / 0.952392578 px`；按 p100×1.1 向上取整，固化兼容门 `0.0011 m / 1.1 px`，test 未参与定门。完整三维/投影残差 p100 分别为 `0.00244140625 m / 1.19049072265625 px`，仅作输入精度记录。
