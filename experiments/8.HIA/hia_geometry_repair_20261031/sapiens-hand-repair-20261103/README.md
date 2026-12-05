# Sapiens 隐藏手修复：六个失败样本

验证 v2 的手部碰撞误判、前伸手误判和隐藏手损失造成躯干变形的问题。用户给出的 7 个路径去重为 6 帧：000024_000087、000035_000029、000035_000036、000068_000229、000078_000088、000085_000215。

## 文件与复现

- `source/`：2026-11-03 16:00 前后服务器 v2 与依赖脚本的原样快照；旧作业继续运行，修复通过独立入口实验。
- `scripts/`：本实验专用的检测证据导出、保守拟合与对照图工具。
- `tests/`：可见性误判、交叠手、梯度隔离与结果回退的回归测试。
- `input/`：从远端取回的观测缓存与记录。
- `report/`：逐帧评审与汇总。
- 远端产物：`/data/shangguanrz/pic-edit-experiments/hia-hand-repair-20261103/` 下按运行名称隔离；禁止写回旧数据根。

## 设计与执行计划

1. 固定原图、DWPose、原始 SMPLest-X 参数、当前 v2 结果的 SHA256；重新导出六帧 Sapiens 点与分数。单独记录推理精度、人体框和模型选项。
2. 先复现回归失败，再实现新的可见性判断：手指可见、仅手腕可靠、隐藏候选、未知；双手接近不直接删除任何一侧，缺少证据不直接判腰后。
3. 使用与参数导出一致的 `flat_hand_mean=False`，验证 mesh 重建误差。身体观测与手部约束分开；隐藏手阶段只允许对应手臂关节改变，固定 torso 与相机。
4. 隐藏候选仅在有双侧缺失、手腕不在胸前且低手部置信度等证据时试验腰后候选。未知侧保留初值；只接受满足独立可见关节门禁的候选，保存回退原因。
5. 缓存观测后运行独立 A/B 目录；逐张检查 RGB、v2 与修复后的 mesh、normal、depth、骨架。指标比较使用相同观测集合，不把隐藏手从分母移除后声称恢复了真实 3D。
6. 更新本 README 的实测结论与命令。六帧属于用户选择的失败集，不能据此声称全量泛化提升。

## 与已有实验的关系

上游为 `HIA_geometry_v1_20261029`、`HIA_processed_v2_full_20261027` 与 `HIA_geometry_sapiens2_refined_v1`。本子实验归入已有 HIA 几何修复实验，当前不替换全量管线。结果需逐帧评审后再决定是否推广。

## 实测结果（2026-11-03）

六帧均完成。[三列总览](report/six_frame_review.jpg) 每行依次是原图、v2 mesh、修复 mesh。`report/comparisons/` 每张七列依次是 RGB、原始 SMPLest-X、v2 normal、修复 normal、v2 depth、修复 depth、修复骨架。`report/summary.json` 为逐帧指标，`report/verification.json` 为独立重建检查。

| 帧 | v2 失败原因 | 修复后目检 | 固定 DWPose 身体点误差：v2 → 修复（px） |
|---|---|---|---|
| 000024_000087 | 下垂手无指节被当成背手，隐藏损失扭曲躯干 | 保留下垂手臂，身体保持原姿态 | 52.91 → 15.74 |
| 000035_000029 | 双手都不可见，但左手被图像高度阈值误判为举拳 | 双侧都试验局部后侧候选，前方手部可见像素均为 0 | 17.80 → 23.66 |
| 000035_000036 | 同上 | 双侧前方假手消失，相邻采样帧分类一致 | 18.87 → 25.79 |
| 000068_000229 | 前伸双手被“碰撞输家”规则删掉一侧 | 保住双臂；局部手指候选更接近下垂手势 | 15.56 → 26.98 |
| 000078_000088 | 前伸手与另一侧误检指节靠近，被当成双侧背手 | 保住前伸手并调整朝向；另一侧仍为 unknown，保留初值 | 33.26 → 50.04 |
| 000085_000215 | 胸前交叠双手被误判为同一只手，躯干严重扭曲 | 保住胸前双手和原始站姿 | 208.75 → 13.81 |

上述误差使用每帧预先选定的同一组 DWPose 身体观测，跨方法可比；不同帧的观测点集合不同。前伸、重遮挡处存在检测器分歧，低可信点在所有候选中一致排除。它不是 3D ground truth，也不是旧横幅中针对 Sapiens 子集的 MPJPE。**4/6 帧的身体点误差比 v2 增大**：固定身体避免扭曲，同时放弃了 v2 对全身观测的部分拟合；不能只凭目检将本实验表述为全指标提升。

- v2 相对原始躯干的最大投影漂移为 32.41–380.86 px，修复六帧均为 0（固定 torso/camera 的设计约束，不是独立准确率）。
- 18 条回归测试在本地和服务器均通过。六帧保存的参数在 CPU 独立重建，mesh 最大坐标误差 ≤3.82e-6 m，投影往返误差 ≤0.00049 px；54 项上游文件 SHA256 检查通过。
- 两帧前伸手的手指候选仅由 Sapiens 支持：000068 左/右手对 Sapiens 的平均距离为 94.83→10.57 / 135.86→27.43 px，000078 左手为 73.46→14.85 px。这仅说明更贴合预测点，不能证明真实手指 3D 已恢复；记录中保留 `uncertain=true`，骨架中不伪造独立确认过的指节点。
- 本轮未验证全量泛化、时序平滑或完整自碰撞。000078 的未知侧仍可能错误，胸前接触的精细拓扑也未解决。

### 服务器使用

当前原始数据根在实验期间被外部操作更名为 `/data/shangguanrz/pic-edit-datasets-test`。原记录仍写旧绝对路径，因此通过显式 `--dataset-root` 映射并核对输入 SHA256；本实验没有移动、删除或改写上游数据。若路径再次改变，先审计并指定实际根目录，禁止静默回退。

```bash
ssh sg
cd /home/shangguanrz/project/pic-edit
PY=/home/shangguanrz/miniconda3/envs/deepgen/bin/python
EX=experiments/hia_geometry_repair_20261031/sapiens-hand-repair-20261103
RUNS=/data/shangguanrz/pic-edit-experiments/hia-hand-repair-20261103

# 现有结果：$RUNS/repair_v3_final_1614/comparisons/
# 重跑必须使用新的目录名；已有目录会明确报错，不覆盖产物。
$PY "$EX/scripts/run_repair.py" \
  --observations "$RUNS/observations_1602" \
  --dataset-root /data/shangguanrz/pic-edit-datasets-test \
  --out "$RUNS/repair_v3_review_new" --forward-fingers

HIA_OBSERVATIONS="$RUNS/observations_1602" \
  $PY -m pytest "$EX/tests" -q --noconftest

$PY "$EX/scripts/verify_run.py" \
  --run "$RUNS/repair_v3_review_new" \
  --observations "$RUNS/observations_1602" \
  --dataset-root /data/shangguanrz/pic-edit-datasets-test
```

`--forward-fingers` 为可选的不确定手指候选；不传可复现首轮保守版本。输入观测由 `scripts/observe.py --out <新的缓存目录> --dataset-root <实际根目录>` 导出，使用 Sapiens2-5B bfloat16；两种拟合分支复用同一份观测。它与旧 v2 的 float32 推理不是完全相同的检测设置，因此本实验重点验证规则回归和几何行为，不能替代正式消融。

远端保留 `repair_v3_trial1_1608`（六帧保守版本）、`repair_v3_fingers_ablation_1612`（两帧手指对照）、`repair_v3_final_1614`（六帧最终实验版）。`repair_v3_final_1615` 是数据根更名时中断的空产物尝试，原样保留，不作为结果使用。运行目录中的 `source/` 和 `request.json` 保存实际执行源码与参数。

## 新增八帧固定规则检查

直接沿用上一轮 v3 源码和阈值，完成 000112_000229、000114_000013、000114_000055、000120_000154、000121_000228、000123_000043、000126_000278、000149_000162。目检为 5 帧明显改善、1 帧部分改善、1 帧未解决、1 帧局部退步；固定 DWPose 身体点误差 4 帧降低、4 帧升高。两侧 unknown 的 000121、000123 仍保留错误初值，000123 的边缘假手还重新露出，不能记为修复成功。

[逐帧结果与复现命令](report/holdout8_1626/analysis.md) 和 [八帧总览](report/holdout8_1626/eight_frame_review.jpg) 已保存。8 帧产物重建检查及 72 项上游哈希检查通过；服务器输出为 `/data/shangguanrz/pic-edit-experiments/hia-hand-repair-20261103/repair_v3_holdout8_1626/`。本轮只扩展验证器的帧数检查和图板输出文件名，分类与拟合源码哈希均与六帧最终版一致。
