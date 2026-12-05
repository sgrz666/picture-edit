# 双人几何融合：Hi4D 缓存试验

本实验用 Hi4D 官方相机与 SMPL 关节评估历史 Multi-HMR 拟合，并以 DWPose 作为独立 2D 观测，检查保守的相机空间平移修正能否降低误差。当前 GPU 驱动与 NVML 版本不匹配，仅运行历史缓存的 CPU 对照，不启动模型。

`scripts/run_cached.py` 校验原图与 Multi-HMR 缓存绑定，按动作划分开发集与留出集，在开发集选择平移上限，输出 JSON 与叠加图。`scripts/fusion.py` 实现双人匹配及修正；`scripts/test_fusion.py` 覆盖交换、匹配歧义、观测冲突和修正边界。

服务器上运行（每次选择新输出目录，不覆盖旧结果）：

```bash
cd '/home/shangguanrz/project/pic-edit/experiments/4.two-man/dual_geometry_fusion_20261029'
/home/shangguanrz/nihaochen/envs/qwen21/bin/python -m pytest scripts/test_fusion.py -q
/home/shangguanrz/project/pic-edit/add/envs/smplestx_bw/bin/python scripts/run_cached.py \
  --project-root /home/shangguanrz/project/pic-edit \
  --output /data/shangguanrz/pic-edit-experiments/dual_geometry_fusion_20261029/run_001
```

产物 `results.json` 记录每帧输入 SHA256、匹配、每档修正、2D 误差、根节点对齐的 3D 误差和运行耗时。叠加图中绿色为官方关节、青色为 DWPose、红色为选定修正后的 Multi-HMR。官方评测时以几何误差选择人物对应（oracle），因此人物对应指标不能当作真实在线识别准确率；DWPose 关键点可能受到遮挡污染。相机外参按现有 `workflow-v2/abc_hi4d_worker.py` 的 world-to-camera 约定。

此实验复用 `workflow-multiple/pairs` 和 `workflow-multiple/fits`；原始拟合缓存无网格，无法计算碰撞或验证 SMPL-X 接触，官方 contact 仅记录非零数量，不能当作接触预测精度。Sapiens2 姿态和新模型推理未运行；此前 `sapiens2_hf` 中现有脚本使用的是 0.4B 分割模型。实验不会改写现有工作流或产物。

## 2026-10-29 CPU 缓存结果

服务器项目提交 `22806a6`；`nvidia-smi` 返回 `Failed to initialize NVML: Driver/library version mismatch`，所以本次没有启动 GPU 推理。`add/envs/smplestx_bw` 中没有 pytest，测试使用既有 `qwen21` 环境，未安装任何包；6 项测试通过。模型状态：Multi-HMR 896L 权重存在，Sapiens2 环境存在，但姿态权重未确认可用。

结果在 `/data/shangguanrz/pic-edit-experiments/dual_geometry_fusion_20261029/run_001/`。原始 12 个目标目录按图片 SHA256 去重后为 11 帧：开发集 dance/hug/pose 共 6 帧，留出集 backhug/taichi/yoga 共 5 帧。开发集比较平移上限 0、0.02、0.04、0.08 米，选出 0.02 米。

- 按每帧两人、各 12 个可对应身体关节统计，开发集平均投影误差从 17.025 降至 16.976 像素；留出集从 16.050 降至 15.675 像素。
- 两张 backhug 都因人物匹配不明确而保留原结果，误差分别为 25.248 和 25.476 像素；留出集其余三帧有小幅改善。
- 开发集中两张 hug 改善，但两张 dance 和两张 pose 变差。两帧分别来自相邻时刻，样本较少，平均值不能证明跨场景泛化，也不能证明 3D 姿态或接触改善。
- 实验只调整每人整体平移，根节点对齐后的姿态误差保持不变；它不是完整 SMPL-X 姿态优化，也没有接入生产 workflow。

下一步在 GPU 恢复后，需重新运行独立模型并验证缓存结论，扩大按人物和场景划分的留出集；再用真实网格及官方接触做有标注的接触、碰撞评估。

## 补充：现有真实网格的碰撞诊断

在 `workflow-v2` 的历史 run 中找到同一张 Hi4D 拥抱图的 Multi-HMR SMPL-X 原始网格和官方 SMPL 网格。`scripts/mesh_diagnostic.py` 先校验两份图片与 `pairs/` 的解码像素一致，再用相同的 2D 融合规则分别计算原始网格、完整平移、碰撞门禁后的结果。它读取历史 run，不修改原文件。

结果：`/data/shangguanrz/pic-edit-experiments/dual_geometry_fusion_20261029/mesh_diagnostic_003/result.json`；包含图片、网格、相机、脚本和阶段记录 SHA256，以及逐人 2D 误差和各档碰撞检查。

- 原始 Multi-HMR 两人关节误差分别为 15.106 / 21.530 像素；完整平移后降至 13.128 / 18.568 像素，但 FCL 相交三角形数从 464 增至 662。
- 复用现有 `safe_contact_scale` 检查 1、0.75、0.5、0.25 和 0 倍步长；所有非零步长都增加相交数，因此接受 0 倍，保留原始结果。碰撞数只描述三角形相交，不是穿透体积或完整安全性度量。
- 官方 SMPL 网格记录 1 对接触，FCL 表面距离约 19.9 mm，未测到三角形相交。官方接触标签与精确表面距离可能存在偏差；SMPL 与 SMPL-X 拓扑不同，不能直接沿用顶点编号来算预测接触精度。
- 这只是开发集中的一帧。估计网格使用假设的 60° FOV 相机，官方网格使用标定相机；两者相机不同，不能把碰撞数差异全部归因于姿态模型或融合。

复现需换用新输出路径：

```bash
cd '/home/shangguanrz/project/pic-edit/experiments/4.two-man/dual_geometry_fusion_20261029'
/home/shangguanrz/nihaochen/envs/qwen21/bin/python -m pytest scripts/test_fusion.py scripts/test_mesh_diagnostic.py /home/shangguanrz/project/pic-edit/workflow-v2/tests/test_abc_collision.py -q
/home/shangguanrz/nihaochen/envs/qwen21/bin/python scripts/mesh_diagnostic.py \
  --project-root /home/shangguanrz/project/pic-edit \
  --estimated /data/shangguanrz/pic-edit-workflow-v2/runs/abc_hug_estimated_same_sources_20261026_v1 \
  --official /data/shangguanrz/pic-edit-workflow-v2/runs/abc_hug_official_20261026_v3 \
  --pair /home/shangguanrz/project/pic-edit/workflow-multiple/pairs/hug_pair00_084_c4_r000 \
  --output /data/shangguanrz/pic-edit-experiments/dual_geometry_fusion_20261029/mesh_diagnostic_004/result.json
```

服务器 GPU 检查：已加载的内核模块为 `580.173.02`，磁盘模块及 NVML 库为 `580.178.04`。本次未修改驱动、未重新加载模块、未启动 GPU 推理。
