# 小红书双人 Native V7 SFT

在小红书同场景照片和视频中，训练 Native Full V7 的双人姿态编辑。Qwen-Image-2.1 保持冻结。4Ref 输入是双人 Source、目标合并骨架，以及按 Source 左右身份排序的两张目标单人骨架。模型训练用目标 RGB 作监督。

## 数据和训练

- 数据位于 `/data/shangguanrz/datasets/xiaohongshu(two)`。照片和视频从当前清单回接到数据集配对目录。每张 RGB 的 SHA256 必须与几何帧索引一致。配对使用 `bg_sim >= 0.83`、`l1_bg <= 26`、`person_col_sim >= 0.52`，两位人物重新检测并要求跨帧身份余弦 `>= 0.38`、相对另一人物领先 `>= 0.05`。按 note、视频和重复 RGB 的连通组划分 train/validation/test，保留拒绝原因。
- Canvas 保持原宽高比，最长边上限 768，按 32 对齐。Native 条件使用已完成的 SDPose 引导 SMPL-X 拟合，经原模型全网格 FK 核验。Source 使用 glintr100 身份、DINOv2 局部特征和带人物归属的细节 Mask。冻结 SDPose 条件以 Wholebody + YOLO11x、置信度 0.30 为口径。当前拟合缺少有效表情和明确的身体接触标签，面部表情参数和 Contact FM 权重关闭。
- 初始化用 `bilibili20k-v7-dual192new.pt`，SHA256 `17b23faec7c39c1c8e0b99f4bd05b82bbfe646eb3695a9336459d44796c72331`。它继承 Bilibili S3 20,000 步 `d1a655a8…` 的 1,054 个共享张量和双人 180+12 步 `eca8f5ec…` 的 89 个 V7-only 张量。新训练建立独立 optimizer 和计数。Qwen model manifest SHA256 为 `a8c34c15ce9632313dec2f1d96ff2629315d6a8d94b657b4539c196b2f6bcebb`，身份 evaluator SHA256 为 `bf059ec89614024682639ef3eaffecd3ef0933aae9c114df4097636d800269d6`。
- 正式预算 3,000 个 optimizer updates，S0/S1/S2/S3 为 300/400/800/1,500，梯度累积 4。用 V7 默认逐人物 FM 和身份对比，加 Source ID 0.2，Source/Target Canvas 可对齐时加背景保持 0.1。每阶段检查实际数据、GPU 梯度和已提交父权重，每 100 updates 保存并跑 validation loss probe。独立 test 仅供训练后评估。Qwen 编码、Native 装配分卡并行，现有训练入口是单 GPU、batch 1。

## 进度及怎么使用

服务器根目录为 `/data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/xiaohongshu-dual-sft-20261127-v1`。

`scripts/select_pairs.py` 生成 `data/selection.json`。 `scripts/qwen_cache.py` 准备 4Ref 提示词、骨架与冻结编码， `scripts/native_assets.py` 构建训练格式及监督。 `scripts/run_pipeline.py` 监管准备、 `scripts/train_sft.py` 调用现有 V7 Trainer。源码快照在 `source/main-c18924f4-dual-canvas-v1`，DINO 提取复用 Bilibili 实验的 `scripts/appearance.py`。验证这轮新增的 Canvas 修复可运行 `python -m pytest tests/test_qwen21_native_dual_v3.py tests/test_native_v7_runtime.py tests/test_native_v7_training.py -q`。

正式筛选锁定 1,261 对，train/validation/test 为 1,074/101/86。Qwen 缓存及 Native 资产均已完成。`scripts/parallel_native.py` 在 GPU 1 和 2 上使用 8 个 worker，复用原目录的 272 对已装配产物，将剩余 989 对按 note 分派。分片计划和退役原装配进程的记录在 `production-parallel-v2/plan.json` 和 `production-parallel-v2/handoff.json`。首次合并的监督侧车引用缺少 schema，数据门禁拦截。使用 `--attempt 3 --reuse-assembled 2` 写出修正清单，沿用原样本顺序、1,261 对 Native 资产和相同 SHA 的 Qwen 缓存。

```bash
# 登录 sg 后执行
ROOT=/data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/xiaohongshu-dual-sft-20261127-v1
RUN="$ROOT/production-parallel-v3"
tail -n 8 "$ROOT/logs/production-prefetch-v1.log"
tail -n 1 "$ROOT"/production-parallel-v2/shard-*/native.log
find "$RUN/output/checkpoints" -name '*.commit.json' | sort | tail -n 5
```

生产数据和梯度报告在 `production-parallel-v3/sft-prefetch-v1/`，每阶段的 `S0-committed.json` 等记录权重路径和 SHA。拿到 commit 后，可在一张空闲卡上用同一份验证清单和相同种子对照初始化与训练后权重。替换 `CHECKPOINT` 为实际已提交文件路径，每次出图使用新输出目录。

`preflight_io.py` 只在 Trainer 的全量数据扫描和后端初始化期间用 8 线程预读，训练按采样器原有顺序读取。使用实际 worker 的 4 个 PyTorch CPU 线程复测 17 对，耗时由 13.96 秒降至 4.75 秒，返回样本顺序一致。梯度 worker 用同一个通过检查的 DataPlan 先写数据报告，再加载模型执行梯度门禁。worker 日志中的 `ordered_preflight_prefetch` 记录实现的 SHA。旧串行验收进程已结束，日志留在 `logs/production-start-v3.log`。

正式 S0 数据与两类真实 GPU 梯度用例已通过。1,074 对训练样本有双人身份对比资格，其中 669 对有背景保持资格。训练 worker PID 2025820 已启动，最初核验时正在初始化。用 `output/segments/*/metrics.jsonl` 中的 `optimizer_updated: true` 统计实际更新，完整 checkpoint 以 `output/checkpoints/*.commit.json` 为准。

```bash
PY=/home/shangguanrz/nihaochen/envs/qwen21/bin/python
SRC="$ROOT/source/main-c18924f4-dual-canvas-v1"
CUDA_VISIBLE_DEVICES=2 "$PY" "$SRC/scripts/run/run_qwen21_native_full_v7.py" \
  --checkpoint "$CHECKPOINT" --manifest "$RUN/validation.jsonl" \
  --model /data/shangguanrz/pic-edit-models/Qwen-Image-2.1 --data-profile full_smplx \
  --pair-index 0 --seed 42 --steps 20 --output "$RUN/output/validation-review-v1"
```

## 双人脸手控制强度与原图 DINO 对照

本轮在 101 对 validation 中按 note 分组。每组取 `SHA256("42:" + pair_id)` 最小的一对，共 25 对；训练和 test 的 note 与此验证面板互斥。输入清单 SHA256 为 `1810894e0d15bbedb2e032963c4c19e61b04fe1e1283439938051636f60e133d`。100 个目标手槽位中 20 个覆盖少于 4 个目标 token，其中 3 个为 0。

历史对照锁定 U2000，权重 `update_00002000_0ec6f6f8d456436e9f7e42dbd0eeabe4.pt`，SHA256 `b9dd980cf4b6271d0594155e5a6fc3d8eff06243b35a3385d9a2034219d654c0`。它是 S3 Joint 第 500 步，父权重为 S2-U1500 `c05f0222…`，上游初始化为 `17b23fae…`。使用 U2000 是为了复现历史留出面板使用的权重及后续 RL 门禁保留的 SFT 基线。

每对生成 6 张，同一 seed 42、20 步、4Ref 和已固定的生产 Qwen 条件缓存。分别为基线、脸几何 0.5、手纹理 0.5、Source detail 0、PoseLink 0.5、从原图直接裁取 DINO。最后一组将 Canvas 裁框逆映射回 Source 原图，在 224² 上用原 DINO 编码；逐项核对 glintr 身份、左右手槽位、几何、有效位和其余输入。

直裁支线已对 25 对完成读回。相较生产 Canvas 裁剪，50 个有效脸 ROI 的平均 patch cosine 为 0.9221，98 个有效手 ROI 为 0.8498，148 个 ROI 都产生了不同的实际 patch。这衡量输入特征的变化；生成质量按六臂配对评分和盲评判断。

在 `sg` 上查看实况：

```bash
RUN=/data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/xiaohongshu-dual-sft-20261127-v1/control-original-roi-20261201T162809Z
cat "$RUN/logs/events.log"
find "$RUN/renders" -name request.json | wc -l
tail -f "$RUN/logs/pipeline-002.log"
```

运行目录中 `panel.json` 记录输入和资产绑定，`raw-dino-002/receipt.json` 记录逐 ROI 特征差异。每张图有 `request.json` 和压缩诊断；`report/paired-summary.json` 汇总 Body17、Hands42 整图和相对腕点 PCK、生成脸自身 SCRFD 五点对齐的 glintr100，以及背景和漏检覆盖。匿名对照图供人工核查。比较结论以完整 25 对六臂产物和实际人工判断为准。

复现时，在同一 SFT 根下分配新的运行目录，复制本节对应的 `scripts/v7_control_*.py`、`scripts/v7_roi_original_dino.py` 和 `scripts/run_v7_control_validation.sh` 至其中的 `scripts/`，建 `logs/` 后执行 `bash scripts/run_v7_control_validation.sh "$NEW_RUN" 2`。调度脚本使用固定的 Qwen SFT 源码快照，并通过 `PYTHONNOUSERSITE=1` 选用对应解释器内的包。

## 起步证据和已有实验关系

双人 192 步贡献 V7 新模块，见上一轮 `native-v7-source-preservation-20261121`。原图缩到训练 Canvas 时，曾触发双人 Relation Raster 的深度有效掩码不一致。修复后两对真实照片通过 Native 资产和 4Ref 缓存装配、真实数据和 GPU 梯度门禁，相关本地回归 21 项通过。小规模 S0 完成并提交第 1 个 optimizer update，梯度范数 0.17551，权重 SHA256 `2e3956a4280fb59268de230af0a89093232b239f5ba08d4c7b99f4efee700c96`，凭据在 `smoke-v2/sft/complete.json`。正式训练从相同迁移初始化独立起跑，效果以生产 checkpoint 的验证出图为准。
