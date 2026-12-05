# 9.hi4d —— Hi4D 双人交互姿态控制与算法横向评测实验族

本目录归档基于 Hi4D 双人数据集的交互姿态生成、多算法几何提取评测与推理门禁实验。

## 里面有什么

- `hi4d_qwen21_dual_20260930/`：Qwen 2.1 双人交互（拥抱、推拉、太极）全轨迹训练与定量评测。
- `mete-test/`：双人紧密交叠场景下的肢体提取对比实验（Sapiens2 vs DWPose vs Multi-HMR vs SMPLest-X）。
- `preview_dwpose_sample/`：Hi4D 双人 DWPose 骨架抽样预览样本对比。

## 去重说明（2026-11-21 清理）

`qwen21_dual_v8/` 的权威全量版本（240 文件，1.2G）在 `experiments/4.two man /qwen21_dual_v8/`；本目录原先只有 5 张对比图板的残根（与 `4.two man /qwen21_dual_v8/eval_pair14_v8_300_v1/` 逐字节一致），已删除。备份：`/data/shangguanrz/pic-edit-cleanup-20261120/experiments_stub_backup.tar.gz`（清单见同目录 `cleanup_manifest.json`）。
