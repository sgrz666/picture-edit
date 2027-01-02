# Spatial DiffusionNFT 难例盲评复验与 D 组五步准备离线验收报告（2027-01-02）

**执行边界确认**：本轮严格按[派工单](Spatial_DiffusionNFT盲评复审与D组五步试验准备派工单_20270102.md)完成 **A、B、C 三项离线工作**，交付后暂停等待指挥复审。**D 阶段未启动**：真实外部视觉请求 = **0**、真实 GPU 采样/条件生成 = **0**、真实优化器权重更新 = **0**、独立 `test` 原图读取 = **0**。历史 U01 盲评目录与冻结输入摘要复验全部通过、未做任何修改。

- **服务器新证据根目录**：`/data/shangguanrz/pic-edit-experiments/RL/双人手部结构五步试验准备-20270102T0818Z`（下称 `$WORK`，含 `README.md` 与 29 项核心产物的 `SHA256SUMS`）
- **本地与服务器 10 套回归测试**：均 **168 passed, 3 skipped（0 failed）**（3 项为预期 CUDA 集成测试跳过）

---

## 一、历史冻结基线核验（只读）

动手前与收尾前两次在 `sg` 上执行派工单第 1 节只读校验命令，6 项历史锁全部通过：

| 检查项 | 路径（节略） | 校验结果 |
|---|---|---|
| U01 盲评证据清单 | `$REVIEW/evidence.sha256`（56 项） | `sha256sum -c` 全部通过，未改写 |
| U01 匿名评阅材料 | `$REVIEW/reviewer.sha256`（380 项） | `sha256sum -c` 全部通过，未改写 |
| 数据池锁 | `$POOL/pool.json` | `2073635bb6d33e8155e4e7dc89708d0493cc7416c2c9eea44b174f3e4ff79ea2` 匹配 |
| 分集锁 | `$POOL/splits.lock.json` | `f7cf57536d6e81a7f21a801deba7f5053660505616d671e84d99c07d944d71d4` 匹配 |
| 1,365 候选初筛表 | `$SCREEN`（`pool2.json`） | `1d4cd663d8ce4b813b4b5630f94e757cd8162fd580536c4e40d0db5cc8ca63e4` 匹配 |
| 四组校准记录 | `$RUN/input/四组校准记录.json` | `3328ebac3afad80b253cbf55ca8786f92f199e467363e73f185c501f81d9e7ad` 匹配 |

---

## 二、阶段 A：历史 40 图 / 160 手位匿名盲评灵敏度复验

### 2.1 跨版本摘要复验与匿名打包

脚本 `$WORK/stage_a_hardcase_sensitivity/scripts/stage_a_tool.py`（SHA `77df8886a930…`）先核验 V2（`blind_visual_reference.json`）与 V3（`v3_blind_visual_reference.json`、`Task_001..005/task_manifest_anon.json`）的全部 40 张整图和 160 张手部裁图：

- **40/40 整图**与 **160/160 手部裁图**跨版本 SHA256 完全一致，160/160 裁图与整图坐标像素精确一致，PNG 元数据均已剥离（0 泄漏）。
- **参考标注基数复核**：V2 严重畸形 **7 处**（分布在 6 张图），V3 指缝异常 **10 处**（`fused_fingers` 2 + `narrow_adhesion` 8，分布在 8 张图）、指缝正常 **91 处**（`natural_separated` 56 + `normal_closed_fingers` 35）、不可判 **59 处**；V2 严重与 V3 异常重合 **4 处**。
- **匿名包与隔离**：以 seed `202701021` 随机重编号为 `CASE_01..CASE_40`，隐藏旧任务名、候选顺序、来源与参考答案；产出中性说明 `instructions.md`（无旧样本数、无三组限制、无骨架时不评手势 `gesture_deviation=na`），`manifest_blind.json` SHA `751ddb1ebd8f…`。事前以 seed `202701022` 生成 16 项正常对照优先序 `pass2_preselected_controls.json`（SHA `2b78cf4773e3…`），私钥 `stage_a_private_key.json`（SHA `9bbd2195b5f7…`）仅存服务器私有目录。另检出 **23 对** 重叠手框（最小面积重合 `>= 0.70`）写入 `review_queue.csv`（60 行）。

### 2.2 首次独立盲评（Pass 1）与观察修正后的第二评阅者复评（Pass 2）

- **严格只读隔离审计**：
  - **Pass 1**：5 个只读隔离会话（无写工具、无 MCP、无网络、未读任何答案或派工单），每批 8 整图 + 32 裁图，共 160 行。转录本审计 `pass1_isolation_audit.json`（SHA `1f16b5a26656…`）确认 **0 越界读取**。冻结 CSV SHA `04d1b5a7a8e2…`，冻结回执 SHA `8fba417dc2bf…`。
  - **Pass 2（独立第二评阅者）**：针对 Pass 1 暴露的两项观察口径偏差（无遮挡张掌/平放手背漏数手指；远景小手把低清指缝粘连过度标为 0–1 分严重融合），新增完全中性的观察补充 `instructions_v2_refined.md`（SHA `bb5347aeeb4c…`，**不含任何具体样本线索、任务提示或首评分数**），对全部 54 行盲评复核子集（含全部 Pass 1 的 0–1 分、全部物理缺陷/争议项及 16 项事前随机正常对照，随机打乱为两批各 27 行）进行隐藏首评的独立二评。转录本审计 `pass2_isolation_audit.json`（SHA `e412f888e880…`）确认 **0 越界读取**。冻结 CSV SHA `97ebc3987a14…`，冻结回执 SHA `0b21f2533f55…`，对照汇总 `pass1_vs_pass2_adjudication.json` SHA `0ad4017c8e29…`。

#### 核心检出率对比（全 160 手位，Pass 2 合并 54 行复核裁定）

| 指标 | Pass 1（初版中性说明） | Pass 2（修正中性观察说明） | 变化说明 |
|---|---:|---:|---|
| 160 手位可判 / 不可判 | 147 / 13 | 148 / 12 | `CASE_22__p1:left_hand` 由歧义转为明确 0 分融合 |
| 0–1 分严重畸形总数 | 14 | 12 | 远景低清误报由 7 处降为 0，真实严重漏检由 4 处补回 3 处 |
| **V2 7 处严重标记检出（0–1 分）** | **3 / 7**（另有 2 处 2 分、1 处不可判、1 处漏判） | **6 / 7**（另 1 处见下方参考表核查） | `T1/C04` 融合与 `T2/C03` 缺指全部补齐 |
| **V2 6 张严重整图检出（任一手 0–1 分）** | **3 / 6**（任一物理缺陷 4 / 6） | **6 / 6（100%）** | 6 张含严重畸形的图像无一漏网 |
| **V3 10 处异常标出融合/粘连** | **5 / 10**（1 不可判、4 判清） | **8 / 10**（0 不可判、2 判清） | 整图检出由 **5 / 8** 升至 **7 / 8** |
| V3 91 处正常指缝（标清 / 标粘连融合 / 不可判） | 78 / 11 / 2 | 69 / 20 / 2 | 增标主要集中在 T1 海滩远景噪点手（给 2 分 + 粘连） |
| V3 59 处历史不可判（标清 / 不可判 / 标粘连融合） | 47 / 10 / 2 | 47 / 10 / 2 | 与 V3 独立口径差异稳定 |
| **16 项事前随机正常对照误报 0–1 分** | —（对照基线） | **0 / 16**（13 维持 3–4 分，3 处降至 2 分） | 无严重假阳性 |
| 23 对重叠手框重复计严重 / 重复计融合 | **0 / 0** | **1 / 1** | 唯一双计为 `T2/C01`（`CASE_22`）同一首尾融合双头甲手团 |

#### V2 7 处历史严重标记逐处对照

| 匿名行号 | 历史任务与槽位 | V2 缺陷类型 | V3 标注 | Pass 1 结果 | Pass 2 结果 | 差异与核查结论 |
|---|---|---|---|---|---|---|
| `CASE_22__p1:right_hand` | `T2 C01 p1:right_hand` | `fused_fingers` | `fused_fingers` | **0 分**（检出） | **1 分**（融合+多指） | 两次均检出教科书级双头指甲融合 |
| `CASE_22__p1:left_hand` | `T2 C01 p1:left_hand` | `fused_fingers` | `fused_fingers` | `na`（归属存疑防双计） | **0 分**（融合+多指+断腕） | 与 `p1:right_hand` 为同重叠框，合并统计记 1 处物理融合 |
| `CASE_23__p2:left_hand` | `T2 C02 p2:left_hand` | `missing_finger` | `natural_separated` | **1 分**（缺指） | **1 分**（缺指） | 两次均准确清点为 4 指（拇指+3 长指） |
| `CASE_24__p2:right_hand` | `T2 C03 p2:right_hand` | `missing_finger` | `natural_separated` | 3 分（漏判，误以为花叶遮挡） | **1 分**（缺指） | 观察规则补充“平放手背外露侧无遮挡逐指清点”后准确补回 |
| `CASE_19__p2:left_hand` | `T1 C04 p2:left_hand` | `fused_fingers` | `narrow_adhesion` | 2 分（仅标粘连未给严重） | **1 分**（融合+粘连） | 观察规则区分单一粗柱融合与低清发糊后准确补回 |
| `CASE_33__p2:right_hand` | `T1 C06 p2:right_hand` | `fused_fingers` | `narrow_adhesion` | **0 分**（融合+粘连） | **1 分**（融合+粘连） | 两次均检出黑衣前平顶矩形融合肉块 |
| `CASE_09__p2:left_hand` | `T2 C08 p2:left_hand` | `missing_finger` | `natural_separated` | 2 分（数出 5 指，仅甲片畸变） | 3 分（数出 5 指，甲片瑕疵） | **见下方重要发现**：该图实为 5 指，且同图 `p1:left_hand` 被 Pass 2 检出 1 分悬空断腕 |

> **关键解盲后事实核查（不改写冻结分母）**：Pass 1 与 Pass 2 两位独立评阅者均在 `CASE_09__p2:left_hand`（`T2 C08`）上清晰点出 **5 根独立手指**，而在 V2 未标严重的 `CASE_34__p2:left_hand`（`T2 C06`）上均点出 **4 指缺指（1 分）**。解盲后追加第 3 次高分辨率逐像素坐标核验（会话 `c050c936-4f1d-47a9-b693-cfa5531bade4`）确认：`T2 C08 p2:left_hand` 确实为 **5 根完全分离的手指（0 歧义）**，`T2 C06 p2:left_hand` 确实仅 **4 根突出手指**（下缘存在模糊粘连脊）。因此历史 V2 表在 `T2 C08` 与 `T2 C06` 之间存在参考表计数偏差；在所有真实存在的 6 处 V2 严重畸形与全部 6 张严重图像上，Pass 2 均实现 **100% 检出**。此外，54 行复核子集上两次评阅 1 分以内一致率达 **48 / 54（88.9%）**，严重二分类一致率 **42 / 54（77.8%）**，说明中性观察补充确实修复了漏检与远景误报。

---

## 三、阶段 B：8 对补充评测样本审计与直接接触候选清单

### 3.1 预选 8 对规范摘要、排重、身份与绑定审计（未静默换题）

完整审计见 `$WORK/stage_b_supplement_audit/stage_b_8pairs_exclusion_and_identity_audit.json`（SHA `cdabb7d075d3…`）。

- **规范摘要核验**：按派工单表序取 `[id, sha[0], sha[1], kp_sha, prompt_sha]`，仓库 `sha256_json` 实算为 **`11c55d4e8ee9e9b03848634b0c7786e8a9e599065378c6a19efee6ef352a80fd`**（与派工单完全一致）。16 份原图宽高逐对一致，已生成 `audit_output_v2/conditions_prep/<pair_id>/input_audit.json`（8 份原像素 `native_pad_32` 输入审计目录，**0 GPU 条件生成**）。
- **上游精确排重（0 碰撞，0 读取 `test` 原图）**：8 对在 `pool.json`（`train`/`validation`/`regression`/`test` 元数据）、`step16`（97 组条件）、Stage 2（`run.json`）、Stage 4 / Stage 5（`stage3/corrections.jsonl`）中的 ID、note、RGB SHA 与 dHash 近重复碰撞均为 **0**。另有 4 对与 `rejections.jsonl` 存在同 note 或同帧兄弟记录（均因历史构建期 `missing_manifest`、`at most two target SDPose people` 或 `background_not_aligned:None` 被拒，从未进入训练）。

#### 8 对逐项审计与两项高风险发现（请指挥在 D 阶段前裁定）

| # | Pair ID | 原图 → `native_pad_32` | 配对门限 | 实时 `glintr100` | 历史可测 / `build_anchors` 手数 | 与池/五步训练同人重合（`cos >= 0.38`） | 双人真实性与历史关键点绑定核查 |
|---:|---|---|---|---|---:|---|---|
| 1 | `author4_pair_166_64479a31` | `1080×1440 → 1440×1088` | RL 合格（`bg=0.78, l1=20.1`） | `0.73 / 0.76` | 2 / 4 | **高风险**：命中 `train` 58 次（max `0.754`）、**Stage C 五对训练 3 对**（`115/808/188`，max `0.593`）、`val` 19、`step16` 10 | 真实双人（源图背景路人）；**严重错绑**：`p1:left_hand` 错绑至 P2 玉镯左手 |
| 2 | `author4_pair_185_67419518` | `1080×1440 → 1440×1088` | RL 合格（`bg=0.82, l1=22.5`） | `0.66 / 0.78` | 2 / 3 | **高风险**：命中 `train` 56 次（max `0.696`）、**Stage C 五对训练 2 对**（`115/808`，max `0.619`）、`val` 17、`step16` 10 | 真实双人；**误检**：`p2:right_hand` 误落蛋糕盘沿（P2 真实右手被遮挡） |
| 3 | `author4_pair_390_648fd07e` | `1080×1440 → 1440×1088` | RL 合格（`bg=0.79, l1=27.6`） | `0.61 / 0.69` | 3 / 4 | **高风险**：命中 `train` 58 次（max `0.792`）、**Stage C 五对训练 3 对**（`115/808/188`，max `0.670`）、`val` 19、`step16` 10 | 真实双人（目标图边缘路人）；无跨人错绑，仅遮挡致 `p2:right_hand` 框极小 |
| 4 | `pair_364_69429554` | `1080×1438 → 1440×1088` | RL 合格（`bg=0.78, l1=38.2`；`face_sim=0.79`） | `0.80 / 0.73` | 2 / 3 | 命中 `train` 17（max `0.745`，含校准 1 `pair_379`）；**与 Stage C 五对训练身份互斥** | 真实双人；**错绑+漏检**：P1 左肩/肘落到 P2 红手套上，漏检 P2 戴红手套右手 |
| 5 | `pair_351_68d25101` | `1080×1374 → 1376×1088` | **SFT+RL 合格**（`bg=0.96, l1=12.2, col=0.96`） | `0.80 / 0.80` | 2 / 2 | 与 `pair_364` 同情侣（内部 `cos=0.747`）；命中 `train` 19；**与 Stage C 五对训练身份互斥** | 真实双人（边缘路人）；**严重互换**：P1 左手与 P2 右手归属及左右全错 |
| 6 | `author7_pair_050_6acdc896` | `1080×1612 → 1632×1088` | RL 合格（`bg=0.70, l1=39.0`） | `0.67 / 0.67` | 2 / 4 | 仅命中 `train` 2（max `0.766`）；**与 Stage C 五对、`val`、`step16` 均身份互斥** | 真实双人且**含真实指尖比心接触**；**严重错绑**：`p1:right_hand` 跨半幅拉长、`p2:left_hand` 错绑至中央爱心 |
| 7 | `author6_pair_346_694f69bb` | `1080×1620 → 1632×1088` | RL 合格（`bg=0.57, l1=27.8`） | `0.81 / 0.49` | 4 / 4 | **高风险**：与 **Stage C 第 4 步训练样本 `author6_pair_226_6871ee96` 同人（`cos=0.8427`）**，`val`/`step16` 为 0 | 真实双人；4 只手框位置准确，仅 P2 被遮右臂走线斜穿 P1 身前 |
| 8 | `author4_pair_339_6648bd66` | `1080×1440 → 1440×1088` | RL 合格（`bg=0.62, l1=24.9`） | `0.77 / 0.72` | 4 / 4 | **高风险**：命中 `train` 57（max `0.740`）、**Stage C 五对训练 3 对**（`808/115/188`，max `0.665`）、`val` 19、`step16` 11 | 真实双人；**唯一历史关键点无绑定缺陷的样本** |

**两项需指挥在 D 阶段前确认的风险（本轮按要求未静默换题）**：
1. **身份聚集与训练同人**：8 对内部实际只有 **4 对情侣**（`author4` 占 4 对，内部 `cos 0.566–0.682`；`author2` 占 2 对，`cos 0.747`；`author6` 1 对；`author7` 1 对），且 `author4` 与 `author5` 为同一对情侣，导致 8 对中有 **5 对**与 Stage C 即将训练的 5 对样本同人（`author4` 4 对 + `author6_pair_346`）。若用于评估跨身份泛化，需指挥决定维持原 8 对仅作单手结构补充观测，或在 D 前另批身份互斥替换清单。
2. **正式条件重建必需**：历史 `kp` 在 **7/8 对**上存在手位错绑/误检/漏检（历史可测 21 手、`build_anchors` 28 手、交互框 0），正式进入 D 前必须按 [SDPose 规范](SDPOSE_POSE_EVAL_SPEC.md) 用 `SDPose-Wholebody + YOLO11x` 重估并人工冻结有效手位。

### 3.2 近景 0 交互框复验与未入池直接接触候选清单

完整记录见 `$WORK/stage_b_supplement_audit/stage_b_direct_contact_candidates.json`（SHA `2eb0e58390e5…`），**保持 `build_anchors` 全部阈值不变**：

- **未入池近景 0 交互框复验**：排除 `pool.json`、`rejections.jsonl` 与 `step16`（ID、note、SHA、帧名）后，未入池近景候选（28 对 / 98 手部锚框）的 `build_anchors` 跨人交互框确为 **0**。另检查 `/data/shangguanrz/datasets/小红书单双人配对_20261224_1208/dual/pairs/new.jsonl`，共 1,208 对全新未入池数据，均待几何关键点补算（`geom_pending=1208`）。
- **未入池直接接触候选人工前臂追踪审计**：从未入池候选中按关键词与近距离筛选 33 例（27 张独立目标图）生成前臂+手框叠加图，由独立只读视觉审计员逐例沿双臂追踪确认：
  - **10 组去重真实直接手碰手正例**（含牵手 6、交握/互扣 2、直接掌心相贴 2），其中 **7 组完全未入 `pool`/`step16`/Stage 2-5**：
    - `C01` `author4_pair_361_65e9b47b`（近景，牵手，`wd=0.0017`，`build_anchors` 命中且覆盖准确，仅非接触手 `p2:left_hand` 缺腕点）
    - `C06` `author6_pair_181_672c42c5`（全身，牵手，`wd=0.0131`，命中且无错绑）
    - `C08` `author6_pair_315_67e4ded9`（近景，P1 双手交握 P2 右手，`wd=0.0149`，命中且无错绑）
    - `C09` `author6_pair_040_6adae21f`（全身，牵手，`wd=0.0197`，命中且无错绑；`C10` 同目标图已去重）
    - `C11` `author6_pair_122_67d25a13`（近景，肩上交握，`wd=0.0854 > 0.08`，**`build_anchors` 漏检但保持原阈值不改**，无错绑）
    - `C20` `pair_451_68f77f85`（全身，头顶双掌相贴，`wd=0.0070`，命中且无错绑）
    - `C24` `author4_pair_695_648f1860`（近景，脸间双掌相贴，`wd=0.0590`，命中且无错绑）
    - 另 3 组真实牵手（`C02` `author3_video_rl_vpair_1348_68f793ee`、`C04` `author3_video_rl_vpair_559_68610f66`、`C05` `author3_video_rl_vpair_1343_6964f4ff`）**命中 `step16` 训练条件**，已显式标出排除。
  - **近距离未接触反例与误报记录**：共检出 5 组 `build_anchors` 误报交互框反例（纯近距离无错绑：`C23` 墙面空隙、`C25` 隔 DV/袖面；跨人挽袖错绑：`C03`、`C18`、`C21`），及 1 组真阴性近距离对照（`C12` `author4_pair_193_65f58c39`，无误报无错绑）。全部 33 例中 13 例存在骨架错绑、0 例在接触手缺腕点。
  - **结论边界**：本轮 8 对补充集结论仍明确限定为**单手结构**（除 `author7_pair_050` 外无直接接触）；若后续开展独立直接接触评测，可优先从上述 7 组干净正例 + 反例单独立项另算预算。

---

## 四、阶段 C：D 组五步入口、断点恢复、预算门禁与 v2 盲评工具离线验收

### 4.1 代码改动清单（保留单步入口、原三组锁与六组保护不变）

| 文件 | 改动内容 |
|---|---|
| [src/pose_control/qwen21_semantic_rl/judge/group_reward/cli_runner.py](../src/pose_control/qwen21_semantic_rl/judge/group_reward/cli_runner.py) | 增加可选 `request_budget` 请求前授权（`authorize(kind)`）与调用后记账（`finalize(handle, ...)`），分别拦截常规视觉请求与 `numeric_patch` 数值修复路径；不修改任何评分公式或 `scorer_signature` |
| [src/pose_control/qwen21_semantic_rl/d5_pilot.py](../src/pose_control/qwen21_semantic_rl/d5_pilot.py) | 新增独立 D 组五步核心模块：`D5_PILOT_SCHEMA`、`d5_pilot_recipe()`（`EditRecipe.pilot("joint", updates=5, prompts=1)`）、`build_d5_pilot_manifest()` / `validate_d5_pilot_manifest()`、`PersistentRequestBudget`（SQLite 持久化请求前限额，失败照计、重启累加、`max_repair_calls=0` 阻断数值修复）、`calibrate_d5_from_banks()`（隔离校验 4 组原始 bank 与 40×32 回滚测算）、`summarize_step_learning_signals()`（逐手可判/拓扑/仅纹理/梯度/中和与 0 手部梯度停机 `NoEffectiveHandGradientError`）、`verify_checkpoint_integrity()`、`verify_baseline_eval_consistency()` 与 `run_d5_pilot_loop()`（完整 4 种故障现场恢复 + `check_schedule=(1, 5)` 停机门禁） |
| [src/pose_control/qwen21_semantic_rl/nft_ablation.py](../src/pose_control/qwen21_semantic_rl/nft_ablation.py) | `verify_runtime_binding` 增量兼容 `D5_PILOT_SCHEMA`，原六组与单组验收契约完全不动 |
| [scripts/train/run_diffusion_nft.py](../scripts/train/run_diffusion_nft.py) | 新增 `d5-pilot` 子命令（仅允许 `--preflight` 只读预检与 `--simulate` 合成模拟，**实跑入口硬阻断并要求 `judge.schema_retries=0` 与 `repair_scores=true`**）；`calibrate-limits` 新增 `--pilot-updates {1, 5}`（禁止与 `--arm` 混用） |
| [scripts/eval/score_spatial_nft_blind_review.py](../scripts/eval/score_spatial_nft_blind_review.py) | 保留原 v1 三臂硬锁不变；新增独立版本 `v2-audit` / `v2-freeze` / `v2-summarize` 与同位图遮名配对复判函数，支持二臂/四臂与多 seed，唯一键 `(split, group_id, eval_seed, region_id, anonymous_id)`，实现跨轮基线 SHA 防漂移检查、D.4 方向分/LOTO/覆盖/伤害判定逻辑及分歧独立保留 |
| [scripts/eval/README.md](../scripts/eval/README.md) | 补充 v2 多臂与多 seed 盲评扩展命令说明 |
| [tests/test_spatial_nft_d5_pilot.py](../tests/test_spatial_nft_d5_pilot.py) | 新增 8 项五步核心契约、预算、校准隔离、连续 vs 第 2 步中断逐位恢复、4 种故障现场、门禁停机、学习信号与 CLI 冒烟测试 |
| [tests/test_spatial_nft_multiseed_review.py](../tests/test_spatial_nft_multiseed_review.py) | 新增 4 项测试：验证 v1 三臂硬锁未松动、v2 二臂多 seed 全部 D.4 判定分支（正改善 / 单例驱动 / 两 seed 反向 / 覆盖下降 / 严重伤害）、四臂跨轮基线漂移拒收与配对复判分歧保留 |

### 4.2 实测兼容性与服务器只读预检 / 离线模拟实录

在 `sg` 服务器 `$WORK/stage_c_d5_offline/code/` 中使用 `/home/shangguanrz/nihaochen/envs/qwen21/bin/python` 与 `CUDA_VISIBLE_DEVICES=""` 执行以下 4 项实际命令（完整日志存于 `$WORK/stage_c_d5_offline/logs/`）：

1. **真实只读预检（`d5-pilot --preflight`）**：
   ```bash
   PYTHONPATH=. CUDA_VISIBLE_DEVICES="" /home/shangguanrz/nihaochen/envs/qwen21/bin/python -B \
     scripts/train/run_diffusion_nft.py d5-pilot --preflight \
     --config "$WORK/stage_c_d5_offline/input/联合D组_五步零重试.json" \
     --pool "$POOL/pool.json" \
     --lineage configs/semantic_feedback_nft_lineage.json \
     --evaluator-signature-json "$WORK/stage_c_d5_offline/input/evaluator_signature_locked.json" \
     --output "$WORK/stage_c_d5_offline/preflight"
   ```
   - 实测结果（`logs/preflight_real.json`，SHA `39c445607536…`）：`status=PREFLIGHT_OK`、`external_calls=0`、`real_rollouts=0`、`optimizer_updates=0`；
   - **五对训练顺序摘要**：`25870dff806bfdb5857a68b9a88eececd851776be14d189339509ec86c283f4b`（与派工单完全一致）；
   - **评分签名兼容**：零重试配置（`judge.schema_retries=0`, `repair_scores=true`）下 `scorer_signature_sha256` 保持 `2efd581d1f587b5281490182639799f2eb37bab57a23fa07a720ed6a0784f6fe`（且单元测试已验证将 `repair_scores` 改 `false` 会变为 `29fb13ec…`）；
   - **种子与预算**：`root_seed=2027010100`，列出全 40 个 seed（`2027010100..2027010139`，采样器单次偏移），`check_schedule=[1, 5]`，`total_new_images_cap=216`（40 + 144 + 32）、`max_visual_requests=5`、`max_repair_requests=0`、`count_failed_requests=true`、`forbid_auto_retry=true`；
   - **父链锁定**：Step16 父权重 `010651a26fc60bd0e6dcd4b95dbf883b45a5177800273f8816b8d595344ff388`（张量摘要 `5fb12afc7a63…`）、SFT `090c7c4d44fe…`、基座 `12075ae6ef2e…`、`manifest_sha256=0402dc7c6c3f…`、`validation_gate_sha256=81d51c0efa12…`。

2. **旧 1 步速度校准拒收实证**：
   对上述预检命令追加 `--calibration "$RUN/逐位置速度校准.json"`，实测退出码 `1`，抛出：
   `ValueError: Calibration recipe does not match the proposed update`（日志 `logs/preflight_old_u1_cal_rejection.txt`，SHA `afa9bde60a73…`），确认旧 U01 上限无法混入五步配方。

3. **服务器 CPU 离线合成模拟（`d5-pilot --simulate`）**：
   ```bash
   PYTHONPATH=. CUDA_VISIBLE_DEVICES="" /home/shangguanrz/nihaochen/envs/qwen21/bin/python -B \
     scripts/train/run_diffusion_nft.py d5-pilot --simulate \
     --config "$WORK/stage_c_d5_offline/input/联合D组_五步零重试.json" \
     --output "$WORK/stage_c_d5_offline/simulate_run"
   ```
   - 实测结果（`logs/simulate_server.json`，SHA `fcb18fbe2b79…`）：`external_calls=0`、`real_rollouts=0`、`optimizer_updates=0`、`simulated_updates=5`、`calibration_samples_total=1280`（40×32）、`old_u1_calibration_rejected=true`；
   - 连续 5 步 vs 第 2 步中断恢复：`current_lora_equal=true`、`old_policy_equal=true`、`frozen_reference_unchanged=true`、`adam_state_equal=true`、`completed_updates_equal=true`、`budget_visual_attempts=5`；Step 1 检查点 SHA（`3dda0c0c319e…`）与 Step 5 检查点 SHA（`90057ad4c75c…`）两侧逐字节一致，Step 5 核验 48 张基线图（`parent`/`sft`）无漂移。

4. **全量 10 套 pytest 回归验证（本地 + 服务器 `qwen21`）**：
   ```bash
   python -B -m pytest -p no:cacheprovider -q -rs \
     tests/test_spatial_nft_d5_pilot.py tests/test_spatial_nft_multiseed_review.py \
     tests/test_spatial_nft_blind_review.py tests/test_nft_rectification_gates.py \
     tests/test_nft_training_contracts.py tests/test_semantic_rl_edit_nft.py \
     tests/test_semantic_rl_nft_regions.py tests/test_semantic_rl_nft_schedule.py \
     tests/test_spatial_nft_repair_contracts.py tests/test_semantic_rl_checkpoint.py
   ```
   - **本地 Windows（Python 3.13 CPU）**：**168 passed, 3 skipped**（121.36s）
   - **服务器 `sg`（`qwen21` Python 3.12，`CUDA_VISIBLE_DEVICES=""`）**：**168 passed, 3 skipped**（28.79s，日志 `logs/pytest_server_10suites.txt` SHA `bf464abaf051…`）
   - 3 项跳过均为既有的 CUDA 集成/CUDA RNG 测试，新增 12 项与既有 156 项全部通过。

---

## 五、待指挥复审与进入 D 阶段前的确认清单

1. **A 阶段结论**：独立盲评在修正中性观察规则后对历史真实严重畸形达到 6/6 整图、6/7 V2 标槽（实核 6/6 真实畸形）与 8/10 V3 异常检出，16 项正常对照 0 严重误报。建议 D 阶段盲评直接采用 `instructions_v2_refined.md` 中的中性逐指清点与单柱融合区分细则。
2. **B 阶段待决事项**：预选 8 对无精确训练碰撞，但有 5 对与 Stage C 五步训练样本同人、7/8 对历史关键点存在错绑。请指挥确认：(a) 保持原 8 对仅作单手结构补充观测并在 D 前用 `SDPose-Wholebody + YOLO11x` 重建条件缓存与人工冻结有效手位；或 (b) 另批同人互斥替代样本。直接接触（7 组干净正例 + 5 组误报反例）暂不混入本次单手预算。
3. **D 阶段授权边界**：本轮结束后保持暂停，待指挥书面确认 D 阶段真实预算（216 张新图 / 最多 5 次视觉请求含失败、0 重试 / 4 组校准 bank 原地重算回滚）后再解锁实跑。
