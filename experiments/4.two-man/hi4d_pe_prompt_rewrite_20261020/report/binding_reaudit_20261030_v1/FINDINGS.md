# Hi4D 动作绑定复审结论（2026-10-30）

现有 v4 修复了逐人编号和缓存拼装，但没有解决“二维投影被当成人体动作事实”的问题；现役 fixed-pair 训练产物也没有随默认路径一起切到 v4。本轮建议状态为 **NEEDS_SEMANTIC_REVIEW**，不能将旧 `READY` 理解为已经通过 3D 动作事实验收或训练端换库验收。

本轮只读核对输入，新增审计脚本、JSON 和证据图；没有重写 v4 库、修改现役 selection/cache/checkpoint、启动训练或调用 PE 重写。检查了 6,558 行最终库、3,000 逐人缓存、1,500 目标，以及固定样本训练的 2 份 condition 和 4 个已训练 segment。后者不能代表服务器所有实验。

## 1. 人物编号与动作事实要分开判断

全库逐人槽位/cache SHA 不一致为 0；target key 路径冲突为 0；npy/png SHA 和 facts 重算不一致为 0。新做的 9 张 live-bank 面板包括完整 interaction，历史 bend09/fight01 例子没有复现旧式整人交换。该结果不证明每句动作都正确。

官方 3D 对最终文本的检查仍发现：

| 最终动作断言与官方 3D 的冲突 | 唯一子句 | 逐人缓存 | 唯一目标 | 库行 |
|---|---:|---:|---:|---:|
| 肘称 straight/nearly straight，实际肘角 <140° | 300 | 277 | 266 | 1,098 |
| 膝称 straight，实际至少一膝 <140° | 35 | 35 | 35 | 174 |

分母为 6,000 手臂子句、3,000 逐人缓存、1,500 目标、6,558 库行。两组重叠，不能相加当总错行数；它们是按明确断言/角度阈值得到的已检出项，不是完整人工错误率。

强反例：

- `test_pair00_yoga00_cam4_000001_000092`：Person 1=B 的较高腕手臂被写成 `elbow nearly straight`；投影角 175.9°，官方 3D 为 **118.70°**。目标图能看到弯曲动作，不能因为骨架投影近直线就写肘伸直。
- `test_pair00_yoga00_cam4_000094_000038`：Person 2=A 被写成 `knees straight`；二维膝角 170.6°/175.4°，官方 3D 为 **133.20°/156.56°**。
- `train_pair10_dance10_cam4_000143_000002`：Person 2=B 的较高腕手臂仍被写成 `crossed toward the opposite side of the body`。官方 3D 的右腕在自身右肩一侧，肩轴归一投影为 **+0.742**（右肩 +0.5、对侧肩 −0.5），并比肩低 **44.3 cm**；目标图中是下垂手臂。二维肩轴守卫没有消除这个假交叉断言。

反例图在 `three_d_counterexamples/`、`live/`，最终统计在 `geometry_audit_final.json`，肩轴证据在 `surface_projection_proof.json`。

## 2. 关键点列语义仍有基础误读

关节序确实是 **SMPL-24**，但列是 **`[u, v, camera_Z, 1]`**，不是 `[x,y,confidence,1]`。第三列全库范围 1.752–4.283 m。

这次不是依据“骨架看着合理”作判断：用官方 `raw/smpl/<frame>.npz` 的 `joints_3d` 与 `sequence_meta.json` 的 R/t/K_512 独立重投影，6 个目标、12 人的 xy 最大误差 ≤1.53×10⁻⁵ px，Z ≤1.19×10⁻⁷ m。A/B 与官方 person 0/1 同时吻合。

`valid_point()` 将第三列用作 confidence。由于当前 Z 都大于 0.05，该错误暂时没有丢关节，但 `visible` 不代表检测置信度或真实可见性。膝/肘弯曲、抬脚、跨身体和物理接触也不能只从二维位置得到。

## 3. 现役训练链仍是旧文本，并且已发生引用漂移

`prepare_qwen21_fixedpair_v5.py` 的新默认路径/schema 已指 v4。但被检查的旧训练链中：

- `data/selection.json` 内嵌 `bank_record.schema` 仍为 v1；两份 condition 都没有 `person_order`，四个已训练 segment 绑定同一份旧冻结缓存。
- 最终 300 步 checkpoint 时间早于 v4 库生成，不能用其输出判断 v4 的效果。
- 旧条件钉住的 bank SHA 是 `ae9a95cc…`，该路径当前文件变为 `f2ec1bbb…`。用真实 SHA 调 `read_condition()` 已复现 **退出码 1 / file-source SHA differs**，当前直接重用这条旧训练链会被拒绝。
- 这两对固定样本的 source-left 都是 A，不能证明 source-left=B 的端到端顺序已经正确落盘。

准确路径、完整 SHA、实际调用 argv/报错和检查范围见 `consumer_audit.json`。仅切 prepare 默认值，不会更新已经生成的 selection、condition、冻结缓存或 checkpoint。

## 4. 不应夸大的疑点

- 724 行的“双膝弯曲 vs 非对称二维膝角”只算二维自洽性候选，不算 724 条实际动作错误。反例 bend09 101→27 A 的二维膝为 102.3°/169.9°，官方 3D 却是 84.32°/83.66°，实际确为双膝弯曲。本轮中途曾将此候选数表述过重，最终已按官方 3D 更正。
- 327 逐人缓存由二维脚高差判 lifted，78 个双踝/双 foot 世界高度差都 <2 cm；世界竖直轴为 Y。没有地面标定，不能把这 78 个全判为抬脚错误。新图检查 taichi 72/73 没有看到明确的整脚离地，仍应使用地面/表面支持证据。
- 154 逐人缓存两腕高度差 <3 px。以 higher/lower 命名缺乏稳定的肢体锚点，应列入近等高腕试点，而不是直接算作人物互换。
- bend09 9→130 的“P2 手在 P1 腿上”来自二维 4.6 px 的接近，对应 3D wrist-to-knee joint 距离 18.64 cm、camera Z 差 18.03 cm。未算出表面距离，不能据此断言发生接触或绝不接触。表面分区权重读取缺 chumpy，未安装依赖，没有伪造表面验收。

## 5. 下一轮修复应如何落地

1. 保留 source-left→Person 1/2 的代码绑定，肢体用官方 SMPL-24 的稳定解剖侧/关节索引绑定。近等高腕不能靠 higher/lower 区分；如使用可视标签，下游图和正文必须使用同一标签契约。
2. 逐人事实表采用官方 3D 肘/膝角、身体坐标系和可靠的支撑/接触证据。二维只描述投影位置；无法证明的接触、离地、朝向细节省略或保留不确定性。PE 负责改写已确认事实，不补动作事实。
3. 在全新、带日期的 pilot 根物化 selection→condition→四张图→frozen index，覆盖历史错例、以上 3D 反例、source-left=B、crossed 和近等高腕；先真调用 `read_condition()` 核对 SHA、人物和图序，再扩库。旧训练根不原地重锁。

## 复现与测试

```bash
ssh sg
EXP='/home/shangguanrz/project/pic-edit/experiments/4.two-man/hi4d_pe_prompt_rewrite_20261020'
PY=/home/shangguanrz/miniconda3/envs/deepgen/bin/python

# 全库逐人对应、官方 3D、最终动作断言重算；stdout 为 JSON
PYTHONDONTWRITEBYTECODE=1 "$PY" -B "$EXP/scripts/audit_v4_geometry_binding_20261030.py"

# 具体官方投影/肩轴/脚高度证据；表面计算不可用会明确记录 model_error
PYTHONDONTWRITEBYTECODE=1 "$PY" -B "$EXP/scripts/audit_v4_surface_projection_20261030.py"

# 从当前 bank 生成完整正文和预期图序的新面板，输出必须用未使用过的目录
"$PY" "$EXP/scripts/audit_v4_live_panels_20261030.py" \
  --out "$EXP/report/binding_reaudit_20261030_repeat/live"
```

本地已有契约测试实跑 `python -m pytest tests/test_hi4d_per_person_rewrite.py tests/test_hi4d_person_order.py -q`：**28 passed，1 skipped**。这套既有测试没有覆盖官方 3D 语义，因此通过它们不能替代本次复审。新审计脚本均已远端 `py_compile`。

运行状态只读检查：PE 18791/18792/18793 的 `/health` 均 HTTP 200；CUDA 可用、空闲 34.18 GiB/83.05 GiB（检查时值），存在 NVML 警告。本轮未启动、重启、停止任何服务或训练任务。
