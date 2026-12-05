# Native V5 双人姿态与身份评测基准

本实验只读已有 `workflow-v2` 质量基线，冻结通过阶段产物 SHA256 和运行指纹核验的样本，单独记录已有 DWPose/GlintR100 指标。Sapiens2-5B 与 AdaFace R100 尚未运行，不能把旧指标当作新模型对照。

- `scripts/freeze.py`：核验已完成的 smoke/formal 任务、四个阶段产物、阶段指纹和输入 SHA256，生成独立清单和历史指标摘要。
- `scripts/benchmark.py`：实现严格关节点分母、双人匹配歧义/重复、缺失脸部结果和阶段 SHA 验证。
- `scripts/test_benchmark.py`：测试漏检、无有效目标、人物交换、重叠/歧义、缺失人脸、产物篡改和阶段指纹失配。
- `scripts/run_dwpose_cpu.py`：在冻结的三个 Native Full smoke 结果上重新运行 CPU DWPose，记录每个关节点、目标有效性、匹配及新口径评分。
- `report/visual_review_001.json`：助手对 3 张 Native Full smoke 结果的视觉初筛，非盲审、未人工复核；不判断身份是否交换。

```bash
cd '/home/shangguanrz/project/pic-edit/experiments/4.two-man/native_v5_eval_benchmark_20261030'
/home/shangguanrz/nihaochen/envs/qwen21/bin/python -m pytest scripts/test_benchmark.py -q
/home/shangguanrz/nihaochen/envs/qwen21/bin/python scripts/freeze.py \
  --campaign /data/shangguanrz/pic-edit-workflow-v2/validation/quality_baseline_20261029_v2 \
  --project-root /home/shangguanrz/project/pic-edit \
  --output /data/shangguanrz/pic-edit-experiments/native_v5_eval_benchmark_20261030/freeze_002

OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 /home/shangguanrz/nihaochen/envs/qwen21/bin/python scripts/run_dwpose_cpu.py \
  --manifest /data/shangguanrz/pic-edit-experiments/native_v5_eval_benchmark_20261030/freeze_001/manifest.json \
  --project-root /home/shangguanrz/project/pic-edit \
  --output /data/shangguanrz/pic-edit-experiments/native_v5_eval_benchmark_20261030/dwpose_cpu_002
```

输出目录必须是新目录；原始实验的图片和 stage 文件只读。旧评测没有逐关节点预测，旧的 `pck_02_all_requested` 以固定 18 点为分母，不能冒称逐帧已校验可见目标的严格 PCK。新 `strict_pose` 接口需要新评测器输出实际的逐点数据后才能用于真实比较。

## 2026-10-30 已完成的 CPU 基线

`/data/shangguanrz/pic-edit-experiments/native_v5_eval_benchmark_20261030/freeze_001/` 冻结了 20 个完成任务：smoke 各 4 个站立、握手、拥抱；formal 8 个站立。另有 1 个尚未完成的任务被排除。清单保存每个 stage 的输出核验结果、输入、生成图、几何与旧模型 SHA256。冻结时的 20 个样本旧评测均检测到 2 人且未走区域回退；这不等于 20 张图都不存在身份或肢体错误。

`dwpose_cpu_001/results.json` 保存 3 个 smoke 代表样本的逐点观测和叠加图，均检测和匹配到 2 人。采用画内目标点为分母、肩髋中点距离归一，PCK@0.2 两人分别为：站立 0.889 / 0.389、握手 0.889 / 1.000、拥抱 0.556 / 0.722。漏检点计入分母；画内不代表真实可见。该归一方式与旧评测的 neck-to-hip 不完全相同，不能直接比较 PCK 值。握手目标腿部来源为估计值，非官方标注。

助手初筛看到站立图伸出手处模糊、握手接触处手指难辨、拥抱图两人手臂和手部重叠且接触附近有粉红色痕迹。这些只是图像观察，不是对身份、接触或伪影成因的定论；其余 17 张尚未视觉初筛。

服务器 `nvidia-smi` 的内核驱动与 NVML 库不匹配，本轮没有启动新 GPU 推理，也没有修改 `qwen21` 环境或训练、既有 workflow。Sapiens2-5B、AdaFace R100 的权重、独立环境和真实推理尚未就绪；新旧模型同集比较、人工盲审和对未查看样本的视觉初筛尚未完成。
