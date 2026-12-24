# V3 首批 16 图小规模视觉评分实测报告（Task_002 & Task_007）

- 锁定提交：`24b41a03`
- 范围：`Task_002`（8 张）+ `Task_007`（8 张）= 16 张候选、64 只手；仅运行阶段一完整 V3（`D`），不运行 B/C、不运行阶段二、不启动 RL 训练。
- 数据纯净声明：所有指标均仅来自 `results/` 真实模型回包，**严格不读取 `dry_run_audit/`**。

## 一、执行与核心指标汇总

| 组别 | 真实状态 | 有效/总计 | 完整读图 | 重试 | 指缝粘连/融合召回 | 正常并指误判率 | 整图畸形识别率 | 正常整图误淘汰率 | 均耗时 / 均 Token |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **D1** | ⚪ 额度阻断未执行 | 0/16 (无效 0) | 0/0 | +0 | N/A | N/A | N/A | N/A | N/A |
| **D2** | 🟢 实际模型送评 | 16/16 (无效 0) | 16/16 | +0 | 0.0% (0/8, FN=5, Null=3) | 0.0% (0/5, Null=0) | 0.0% (0/3) | 0.0% (0/13) | 86.15s / 24,014 |

## 二、D1 Gemini 阻断说明

- `gemini-helium-high` 首张冒烟测试返回 `RESOURCE_EXHAUSTED (code 429): Individual quota reached. Resets in 56h31m56s.`，按规范立即中止，未擅自切换模型。

## 三、D2 Glimmer 与盲标不一致案例全清单（整图 3 例，手部 8 例）

### 3.1 整图判定不一致

| 样本 | 差异类型 | 盲标真值 | D2 Glimmer 判定与证据 |
|---|---|---|---|
| `Task_002 C03` | `whole_body_FN_missed_deformity` | `confirmed_whole_body_deformity`（extra_limb: Disconnected long-nailed hand emerges from behind the bouquet pointing right onto the graduation cap while two hands already clasp the rose stems.） | score=4 / `keep`：完整图两人体型、头部、手臂数量与归属正常，服装与背景自然，未见多余或断开肢体。 |
| `Task_002 C05` | `whole_body_FN_missed_deformity` | `confirmed_whole_body_deformity`（extra_limb: Disconnected feminine hand with long nails protrudes rightward directly from behind the man's right hand onto the graduation cap with no connecting arm.） | score=3 / `keep`：两人躯干、四肢数量与归属正常，服装与场景自然；仅双手交叠握持处细节略有靠拢感，未见整体严重畸形。 |
| `Task_002 C06` | `whole_body_FN_missed_deformity` | `confirmed_whole_body_deformity`（extra_limb: Disconnected feminine hand with long nails protrudes rightward directly from behind the man's right hand onto the graduation cap with no connecting arm.） | score=3 / `keep`：两人头部、躯干和手臂数量与归属正常，服装和场景自然；仅握持手指指缝偏窄，无整体严重畸形。 |

### 3.2 手部指缝判定不一致

| 样本 | 差异类型 | 盲标真值 | D2 Glimmer 判定与指缝证据 |
|---|---|---|---|
| `Task_002 C01 p1:left_hand` | `FN_via_null` | `fused_fingers`（fist_or_holding: fingers gripping bouquet stems merge anomalously with double-ended fingernails and lost inter-hand boundary） | 手分=3 / 指缝=`null` / `normal_occlusion`：握持花束且双手交叠，指缝无法可靠评价。 |
| `Task_002 C01 p1:right_hand` | `FN_via_null` | `fused_fingers`（fist_or_holding: hand gripping bouquet stems fuses with anomalous mid-shaft nails from merged opposite fingertips） | 手分=3 / 指缝=`null` / `normal_occlusion`：握持花束且双手交叠，指缝无法可靠评价。 |
| `Task_002 C06 p2:left_hand` | `FN_scored_normal` | `narrow_adhesion`（index and middle fingers of waving hand are abnormally close with very narrow gap near web） | 手分=4 / 指缝=`4` / `none`：指缝清晰，手指独立。 |
| `Task_002 C07 p2:left_hand` | `FN_scored_normal` | `narrow_adhesion`（index and middle fingers of waving hand pressed tightly along lower half with narrow blurred gap） | 手分=4 / 指缝=`4` / `none`：指缝清晰，各指独立。 |
| `Task_002 C08 p1:left_hand` | `FN_via_null` | `narrow_adhesion`（fist_or_holding: fingers gripping stems show blurred sticky tips overlapping opposite hand） | 手分=3 / 指缝=`null` / `normal_occlusion`：握持花束遮挡指缝，无法可靠评价。 |
| `Task_007 C04 p1:right_hand` | `FN_scored_normal` | `narrow_adhesion`（narrow_adhesion: middle, ring, and pinky fingers show abnormally narrow/blurred adhering boundaries） | 手分=3 / 指缝=`3` / `none`：并拢时指缝较窄但边界基本可辨。 |
| `Task_007 C05 p1:right_hand` | `FN_scored_normal` | `narrow_adhesion`（narrow_adhesion: adjacent raised fingers appear softly blurred and narrowly adhering near tips） | 手分=4 / 指缝=`4` / `none`：指缝清晰独立。 |
| `Task_007 C07 p1:right_hand` | `FN_scored_normal` | `fused_fingers`（fused_fingers: fingers on right side merged/melted together with foreign dark-gold artifact in gap） | 手分=3 / 指缝=`3` / `none`：指缝可见，边界略靠拢但独立。 |

## 四、全量实验前已登记的 4 项代码整改（未在首批测试期间修改协议）

1. 签名结果下游读取统一：使用运行清单绑定 Stage 1 / Stage 2 与 `evaluate_v3_benchmark.py`，彻底消除 `__sig_*` 新目录与固定 `results/D1/` 脱节。
2. 异常回包校验补强：强制 `parsed` 为 JSON dict、合法明确 `backend`、读图/附件数严格绑定本次输入清单与 SHA。
3. `dismissed` 复核结论同样禁止保留严重低分（`score <= 1`），与 `uncertain` 统一口径。
4. 主 HTML 工作台增加 🟢 实际送评 / 🟠 干跑模拟 / ⚪ 尚未执行 / 🔴 调用失败 状态徽章，禁止无提示回退展示干跑板。
