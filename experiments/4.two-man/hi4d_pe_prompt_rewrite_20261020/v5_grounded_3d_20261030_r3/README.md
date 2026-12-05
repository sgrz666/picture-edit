# Hi4D v5：官方 3D 动作事实与固定人物绑定

## 目的与结果

修复 v4 将二维投影角、腕高和像素接近写成人体动作的问题。新版使用官方 SMPL-24 `joints_3d` 确定肘膝弯曲、躯干倾斜、手相对肩腰的位置与身体侧别；Person 1/2 继续由源图 source-left 身份固定，左右肢体使用解剖侧固定关节 ID，不再按手腕高低命名。

最终完整库为 **6,558 行**：train **5,358**、val **600**、test **600**；包含 **1,500 目标、3,000 逐人事实缓存**。源图人物水平不可分辨的原 42 行仍排除，未猜顺序。源码与 v1–v4、r1/r2 产物保留。

独立验证器对全部官方 3D、相机投影、人物/肢体、6,000 手臂与6,000腿部子句、完整正文和 SHA 逐项重算，**6,558/6,558 行通过，0 错误**。这表示生成文本符合本库明确的几何规则，不等于模型出图效果已验证。

## 里面有什么

- `prompts/hi4d_{train,val,test}_prompts_v2.jsonl`：最终库，schema 为 `hi4d_pei2i_q4_plan_a_v5`。文件名保留兼容形式，版本以 schema 和 SHA 为准；`train.jsonl` 等为同内容别名。
- `records/{split}/<pair_id>.json`：逐条最终记录，保留 source-left、解剖侧句子、3D proximity、投影布局和输入来源。
- `person_cache/{split}/`：固定 A/B（官方 person 0/1）的事实、关节索引、阈值、官方 raw/camera/npy/png SHA。
- `provenance/hi4d_grounded_v5.py`：不可变生成器快照，SHA `7b275a34b36969e21a50d5d81d12e60946dc223ddef6d0a215854e0d13d8bdbd`。
- `report/build_summary.json`、`BUILD_COMPLETE.json`：构建数量与来源；构建完成不替代独立验收。
- `qa/comparison_v1/`：12 张 v4/v5 与目标图对照，含历史错误、source-left=A/B、crossed、近等高腕、投影中心重叠、真实 3D 跨身体。L/R 叠字仅用于 QA，没有偷偷改正式控制图。
- `READY.json`：本轮发布范围和验收索引。

官方 npy 列为 `[u,v,camera_Z,1]`，不是 confidence。手臂/腿分别表述，不把“一膝弯”写成“双膝弯”。互动只在真实 3D 距离 ≤0.20 m 时写 `near`，不将其等同于物理接触。没有地面或表面证据的离地、接触、头部朝向和距人体表面远近细节不写入正文。3D 线段距离数值仍保留供审计。

## 下游状态与使用

服务器目录：`/home/shangguanrz/project/pic-edit/experiments/4.two-man/hi4d_pe_prompt_rewrite_20261020/v5_grounded_3d_20261030_r3`。

`scripts/data/prepare_qwen21_fixedpair_v5.py` 的 Hi4D 默认 bank/schema 已指向此版本，Hi4D 必须指定全新 `/data/shangguanrz` 输出目录。不会重锁旧 pilot，也不会继承旧任务的自动 300 步授权；旧版本只可通过显式 bank/schema 参数选择。

已物化的新 consumer 根：
`/data/shangguanrz/pic-edit-experiments/qwen21_hi4d_dual/hi4d-v5-grounded-binding-pilot_20261030_r3`

实测 **7 条真实四图 condition** 与 **2 条已有 typed body/local 资产的新 Native V5 样本**读取通过；bank/image/prompt SHA、人物顺序、图3/4交换五种负例全部拒绝。全部 6,558 提示词用实际 tokenizer 检查，最大 **501 tokens**；9 组四图的实际 processor 输入保留完整人物2和正文尾部。

**本轮未训练，也未编码新的冻结文本/VAE cache。** 全库 typed body/local 缓存未重新导出；已有 pair12 两条只复用核验过的几何资产并绑定新 condition。consumer 配置明确 `training_ready=false`、`cache_identity=null`、预算未绑定；旧 V1 frozen cache 不会挂到新提示词下。

```bash
ssh sg
cd /home/shangguanrz/project/pic-edit
EXP='experiments/4.two-man/hi4d_pe_prompt_rewrite_20261020'
PY=/home/shangguanrz/nihaochen/envs/qwen21/bin/python
DATA=/data/shangguanrz/pic-edit-experiments/qwen21_hi4d_dual/hi4d-v5-grounded-binding-pilot_20261030_r3

# 直接复验现有新输入；预期 conditions_passed=7、typed_pairs_passed=2
"$PY" "$EXP/scripts/build_v5_binding_pilot.py" verify --output-root "$DATA"

# 如需自行选择样本，使用从未存在的新目录；默认读取本 r3 库
"$PY" "$EXP/scripts/build_v5_binding_pilot.py" build \
  --output-root /data/shangguanrz/pic-edit-experiments/qwen21_hi4d_dual/hi4d-v5-binding-yoga-dance_20261030_v1 \
  --pair-id test_pair00_yoga00_cam4_000001_000092 \
  --pair-id train_pair10_dance10_cam4_000143_000002
```

## 验证与关系

完整独立结果在实验 `report/independent_v5_full_r3_20261030_v1/`；新 consumer 证据在实验 `report/binding_reaudit_20261030_v1/consumer_v5_r3_*.json`。根任务已重新执行实际 consumer 读取，并逐图检查全部12张最终对照图。

```bash
# 全量独立复验；out 必须是新目录
/home/shangguanrz/miniconda3/envs/deepgen/bin/python \
  "$EXP/scripts/verify_hi4d_grounded_v5.py" \
  --bank "$EXP/v5_grounded_3d_20261030_r3" \
  --out "$EXP/report/independent_v5_repeat"

# 本地契约/回归测试，实测74 passed、1 skipped
python -m pytest tests/test_hi4d_grounded_v5.py tests/test_hi4d_grounded_v5_verifier.py \
  tests/test_hi4d_v5_consumer.py tests/test_hi4d_per_person_rewrite.py tests/test_hi4d_person_order.py -q
```

本地跳过的是依赖远端 Native 模块的旧测试；真实 Native 读取已在 sg 单独运行。上游为官方 Hi4D raw SMPL 与原 6,600 配对清单，保留 6,558 可明确绑定的行；本版本替代 v4 成为新准备任务的默认提示词库，历史训练结果仍属于原版本。
