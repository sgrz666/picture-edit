# Hi4D 双人复杂交互全量提示词重写流水线 (Q4_K_M 5并发版)

> **当前默认库（2026-10-30）**：[v5_grounded_3d_20261030_r3](v5_grounded_3d_20261030_r3/README.md)，schema `hi4d_pei2i_q4_plan_a_v5`。共6,558行，官方3D事实与固定解剖侧生成，完整独立验收0错误；新consumer已实读7条四图与2条typed样本。旧版历史过程保留如下，旧 `READY` 不代表v5或历史训练已换库。新配置未编码冻结缓存、未训练，使用与复验命令见v5 README。

## 1. 实验目的
解决 Hi4D 双人姿态控制在复杂物理接触（拥抱/推拉/击掌/双人舞）下的提示词表达贫乏与肢体交错混淆问题。传统 Hi4D 训练仅依赖模板化短句（如 `"Make the two existing people hug..."`），导致双人检测不稳和身份互换（Identity Swap）。本实验使用社区 GGUF Q4_K_M 量化模型（配合 FlashAttention 与 MTP 投机解码），采用 5 图像输入方案（A + 双人总骨架 + 人物1分立骨架 + 人物2分立骨架 + B目标真值图）重写 Hi4D 全量 6,600 对交互数据（test: 600、val: 600、train: 5,400）。

## 2. 核心图谱顺序与下游 Qwen 契约
严格保证图像编号与下游图像生成基座 Qwen 100% 对齐，杜绝编号冲突：
- **PE-I2I 提取输入（5 图）**：
  - `<image1>`: 源图 A（两人原貌、衣服、鞋子、影棚环境）
  - `<image2>`: 目标 B 双人总骨架（全局相对距离、交互拓扑）
  - `<image3>`: 目标 B 人物 1 独立骨架（左侧人，消除重叠遮挡关节歧义）
  - `<image4>`: 目标 B 人物 2 独立骨架（右侧人，消除重叠遮挡关节歧义）
  - `<image5>`: 目标 B 真值图（仅供 VLM 理解真实接触物理与交互，绝不流入下游）
- **下游 Qwen 生成输入（4 图）**：
  - `<image1>`: 源图 A
  - `<image2>`: 目标 B 双人总骨架
  - `<image3>`: 目标 B 人物 1 独立骨架
  - `<image4>`: 目标 B 人物 2 独立骨架
  - **第 5 张图完全移除**（目标 B 为训练时的监督 Target，推理时不存在）。
- **提示词净空契约**：提示词中严格**杜绝出现 `<image5>` 或目标图字眼**，下游两套协议编译输出：
  - `compiled_prompt_training`：角色词代换版本（防过拟合）；
  - `compiled_prompt_inference`：标准 4 图前缀契约，指导基座直接出图。

## 3. 并发架构与性能（5 Worker）
- **5 个独立 Server/Worker 隔离运行**：端口 `18791` ~ `18795`，每个 Worker 独立分配 CUDA 流与上下文，互不阻塞。
- **显存占用**：单 Worker 仅占约 6.8~8.6 GiB，5 Worker 总显存约 35~42 GiB，在 85GB 的 RTX 6000D 上稳定运行，保留充足裕量。
- **吞吐速度**：单条平均耗时仅 2.3 秒，5 Worker 全开全卡吞吐超 800 tok/s，6,600 对全量耗时预计仅约 **50 分钟**。

## 4. 目录与工具链
- `scripts/pe_rewrite_hi4d_q4.py`：重写核心逻辑，集成两轮重试、格式自愈清洗、两套协议编译与 QC 抽检。
- `scripts/run_shards_q4.sh`：5 路 Worker 并发启动脚本。
- `scripts/run_full_q4.sh`：全量自动化执行（`test -> val -> train`），保证每个 split 100% 完成后再推进一步。
- `scripts/watch_full_q4.sh`：看门狗守护进程。
- `records/{test,val,train}/`：逐对 JSON 记录，记录 SHA256 校验、耗时与纯净文本。
- `prompts/`：最终产出的完整清单（`hi4d_{split}_prompts_v1.jsonl`）。
- `qc/`：抽样质检报告（`hi4d_qc_report_24_samples.md`）。

---

## 6. 2026-10-27 全量逐条审查：`<image3>` 的左右前提被系统性写反

审查材料在 `report/prompt_audit_20261027/`（`FINDINGS.md` 是结论，
`audit_items_scored.jsonl` / `report/claim2_20261027/claim2_items.jsonl` 是逐条判定，
`panels/` 是 147 张 5 格证据图）。审查脚本 4 个，都在 `scripts/audit_*.py`。

**结论：这份 bank 不能直接用于训练或评测。**

第 2 节写的"`<image3>`: 目标 B 人物 1 独立骨架（左侧人）"与数据实际不符：
`pe_rewrite_hi4d_q4.py:336` 的 `image_keys` 顺序是
`[source_rgb, target_pose_combined, target_pose_A, target_pose_B, target_rgb]`，
所以 `<image3>` 恒等于**跟踪身份 A** 的骨架，与左右无关。
而注入到每条提示词里的固定句
`<image2> defines the combined dual-person spatial layout, while <image3> guides person 1 on the left and <image4> guides person 2 on the right`
在 **6,600/6,600 条**中原样出现。

按三种独立量法（关键点 npy / 分割掩码 / 骨架 PNG，互相不一致的只有 6 条，且那 6 条是两人质心间距 0.3 px 的真重叠帧）实测：

- A 在源帧与目标帧都偏左：3,506 条（53.1%）；都偏右：2,960 条（44.8%）；两帧之间左右互换：134 条（2.0%）。
- 逐条比对"提示词把 `<image3>` 说成哪一侧"与几何：
  **`WRONG_binding` 2,663 条（40.3%）**——提示词命令"源图左侧的人"去做 `<image3>` 的姿势，
  而 `<image3>` 是右侧那个人的骨架，等于身份/动作互换；
  `contradictory_text` 935 条（14.2%）；`ok` 只有 2,925 条（44.3%）。
- **test 划分最严重：600 条里 455 条（75.8%）错绑**，val 29.0%，train 37.7%。
  ⇒ 用这份 bank 算出来的任何 test 指标都不是模型能力的读数。
- 错绑按动作族成片出现：`argue / backhug / bend / jump / pose / taichi / yoga` 7 族 ok=0；
  `basketball / game / highfive` 3 族 WRONG=0。同一序列内 A/B 的左右关系由编舞决定、恒定不变，
  所以这是可一次性用几何修掉的系统性偏差，不是随机噪声。

其它实测（顺带记录，避免下次重复查）：

- 净空契约的字面项通过：`<image5>` / "fifth image" 残留 **0 条**；但 **63 条**用
  "target reference photograph / target reference pose" 等说法指代生成器看不到的目标图。
- 五段固定文本（含上面那句错误前提）在 100% 条目中出现，占每条词数 **30–50%**；
  全库最后 170 字符完全相同。正文零完全重复。
- PE 脚手架残留 10 条、模型自言自语残留 7 条、要求第三人 9 条、词数越界 28 条（中位 240 词）。
- `<image2>` 合并骨架其实按身份着色（抽样 500 条：A=红、B=蓝 494 条成立），
  而提示词几乎从不引用这个线索（test 0/250、train 4/250）。

修法（按代价）：出 `pairs_1500_*.jsonl` 时按**源帧**质心 x 重排 A/B（需换位 3,014/6,600 = 45.7%），
删掉注入模板里那句左右断言，把逐对几何事实写进 `SYSTEM_SUFFIX_5IMG`，然后**重跑重写**
（正文的肢体描述是照着当时那张骨架写的，只换位不换文本会把描述张冠李戴）；
134 条两帧左右互换的对子在任何"左侧人"式表述下都会错，建议按身份词改写或直接剔除。
重跑前先把本次的三量法判定与断言抽取固化成 `assemble` 之后的门禁。

---

## 7. 2026-10-28 整改后复审：库已重生成，但重排只做了"重写侧"

第 6 节的问题已经动手修：`prompts/` 被整份重生成（schema `hi4d_pei2i_q4_plan_a_v2`，
md5 test `08814361…` / val `318f046d…` / train `e7d38e5c…`），旧库挪到
`prompts_backup_flawed_20261027/`、`records_backup_flawed_20261027/`。
新增 `scripts/pe_rewrite_hi4d_q4_v2.py`（按源帧掩码质心定 `left_actor`，把
`pose_{left_actor}` 作为 `<image3>` 喂重写模型，并给交叉对子注入 layout 事实）、
`run_full_3workers_hi4d_q4_v2.sh`（5→3 worker）、`audit_v2_geometry_and_contact.py`。

**确实改好的**（同口径复测，见 `report/reaudit_v2_*`）：编造接触 468→**208**（7.1%→3.2%）、
"照抄源图"154→**60**、`is_crossed` 134 条与我上一轮独立测量逐条吻合、`<image5>` 仍为 0。

**但仍未修好，且换了形态**：新提示词 6,600/6,600 含
"`<image3>` guides person 1 on the left **in `<image1>`**"，而训练装配器
`scripts/data/assemble_qwen21_fixedpair_v5.py:129` 用**几何槽位 0/1** 渲染 `<image3>/<image4>`，
槽位 0 恒等于跟踪身份 A（`prepare_qwen21_fixedpair_v5.py:207-208` 把 `person_mask_A`
指向 `img_seg_mask/4/0/`）；全仓除重写脚本外**没有任何 .py 读 `left_actor`**。
⇒ `left_actor=B` 的 **3,014 条（45.7%）**：正文 Person 1 的肢体描述来自 B 的骨架，
而 `<image3>` 喂的是 A 的骨架——**文与图不符**（上一版是"标签错、描述与图一致"，
这一版连描述都对不上图）。test 划分 449/600 = **74.8%** 仍错（上一版 75.8%）。
逐条看图复核见 `report/reaudit_v2_scored/findings_v2_agent_*`。

**整改新引入的污染（QC 数值被写进指令）**：字面像素数值 **3,522 条（53.4%）**、
回显自身 `min_keypoint_distance`（`at a distance of 3.3 pixels`）**288 条**、
点名骨架颜色（`matching the blue skeleton in <image3>`）**1,295 条（19.6%）**、
硬否定 `no physical contact / no hug / remain separated` **2,820 条（42.7%）**。
最严重的是：流水线自己注入"直接接触（≤20px）"事实的 4,668 对里，
**1,391 对（29.8%，占全库 21.1%）最终文本反而否认接触**——新加的"别从 `<image1>` 抄接触"
护栏被模型过度执行。注入的距离数值本身没错（独立复算 6600/6600 一致，最大差 0.05 px）。
134 条交叉对子里 87 条说明正确、47 条未提及、**0 条写反**；另 8 条未交叉却写 "crossed"。
声明的 45–80 词约束实际只有 **41/6600** 达标。

**你自己的审查脚本不能当放行依据**：`audit_v2_geometry_and_contact.py` 的左右这项是
`left_actor`（流水线用源帧掩码写的）vs 同一批掩码 ⇒ 恒等，且**从不读提示词文本、
从不核对实际喂进 `<image3>` 的是哪张图**，所以它报 `6600/6600 correct`；
接触这项跳过 20–50 px 档、`≤20 px` 分支不看正文；泄漏打印把比例硬编码成 `(0.00%)`。

**另一处会直接抛错**：`prepare_qwen21_fixedpair_v5.py:46` 仍钉 `plan_a_v1`，
只读复现确认两条被钉 pair 都 `schema_ok=False -> would RAISE`，`selection.json` 的 sha 也已失效。
现在还没炸是因为全量条件数据尚未装配（`geometry_v3_v3/pairs.jsonl` 只有 2 行）——
**趁还没装配，把槽位顺序按 `left_actor` 改掉是代价最低的时刻。**

---

## 8. 2026-10-28 已修：装配器按 `left_actor` 排 `<image3>/<image4>`

完整改动清单与验证见 `report/reaudit_v2_scored/FIX_20261028.md`。要点：

- 新增 `src/pose_control/qwen21_full/native_v5/person_order.py`：源帧左侧人复算（<20 px 判不可解析）、
  `left_actor` 字段校验、"正文对 `<image3>` 的断言 vs 实际喂入身份"硬判据；歧义措辞与骨架颜色降为告警。
- `scripts/data/assemble_qwen21_fixedpair_v5.py` 改为 `person_0_pose ← pose_{left_actor}` 并写入 `person_order` 溯源；
  `native_v5/conditioning.py` 对带溯源的条件强制校验，矛盾即 `raise`；
  `prepare_qwen21_fixedpair_v5.py` 的 schema pin 升到 `plan_a_v2`（否则新库直接被拒）。
- `pe_rewrite_hi4d_q4_v2.py` 去掉 `contact_fact` 里的 `{min_dist:.1f} pixels` 与
  "DO NOT copy any hug, hold, or contact … separated" 那条护栏（后者引发 1,391 条自我否定）。
- `audit_v2_geometry_and_contact.py` 的循环论证已拆：现在分别查"字段 vs 掩码"与"文本 vs 实际喂图"，
  打印里硬编码的 `(0.00%)` 改为实算。
- 验证：`tests/test_hi4d_person_order.py` **12 passed**（含用真实 pilot 条件注入矛盾声明必须抛错）；
  回归 **92 passed**（`test_tiktok_prompt_bank_contract.py` 的 11 个失败经核为基线失败）；
  全量门 `report/person_order_gate_20261028/`：**新顺序硬失败 0/6,558，旧顺序 2,972**，
  42 条源帧重叠判不可解析并拒绝。
- 已做（10-28 点头后重跑）：按新模板重跑 6,600 条清存量污染，落在全新目录 `v3_plan_a/`，
  不覆盖任何旧产物；见下面第 9 节。

## 9. v3 重跑与第二轮审查（2026-10-28）

详表在 `report/V3_AUDIT_20261028.md`，这里只留能被反查的硬结论。

- 顺序修复**成立**：已完成的 1,269 条 v3 记录逐条过 `verify_condition`，硬失败 **0**；
  侧别断言 `left` 1,197 / `contradictory` 72 / **`right` 0**（旧缺陷的签名"把 `<image3>` 说成右边的人"
  归零）。72 条 `contradictory` 逐条读原文，形态是同句并列跨人
  （`…skeleton in <image3> and the right person's body…`），不是弄混，因此只作告警。
- 看图侧 72 面板（3 个独立 subagent 开图核对）：实喂图与实测左侧全部一致；
  但 **10/72 的逐人描述绑错了骨架**（交叉拥抱、照抄源图姿态、服装锚点写反），
  这是重写模型自身的问题，字符串清洗修不了，需按 `is_crossed`/hug 族逐人重喂重跑或剔除。
- 新暴露两类**散文级**缺陷：把无色的 `<image3>`/`<image4>` 叫成"红色/蓝色骨架"
  （v3 test 93/600、val 105/600；v2 全量为 1,336/6,600 = 20.2%），
  以及指令残留 `without mentioning the target interaction.`（v3 50 条，v2 为 0——
  是我删掉硬否定护栏后模型改抄的那句）。像素数值 v3 已 **0** 条，v2 是 2,693/6,600 = 40.8%。
- `scripts/purge_v3_text_defects.py` 做确定性清洗：颜色只删形容词、保留 `the skeleton in <image3>` 绑定，
  与判据共用 `SLOT_COLOUR_CLAIM` 同一把尺并迭代到不动点；`rewritten_prompt` 不动以保可追溯；
  改动的字段重算 sha；`side_ambiguous`/不可解析记录从库中剔除而不是蒙顺序。
  护栏（记号消失或文本掉 15% 即整轮拒写）当场拦住了我第一版"删整括号"会把唯一 `<image3>` 删没。
  已在 `/tmp` 独立副本上验过 `--apply`：294 记录 + 6 bank 重写、备份齐全、bank 颜色残留 0、
  硬失败 0、图片零改动、与真库对比原始输出差异 0 条。
- 装配器加了身份↔槽位的**声明核对**守卫（`scripts/data/assemble_qwen21_fixedpair_v5.py`）。
  第一版我写的是"像素自证"，拿 `points[slot_of[...]]` 当期望值——而引导图正是同一个 `slot_of` 渲染的，
  等于被测命题给自己作证；把 `slot_of` 故意反转跑一遍，它照样通过。于是换成几何行按帧声明的
  `source_person_ids`/`target_person_ids` 来核对硬编码映射，并加"两张单人骨架 sha 不得相同"。
  两侧探针都过（隔离根 `/data/shangguanrz/_probe_asm_pixel_proof_20261028`，真库文件清单 sha1 前后一致）：
  出厂映射装配成功且守卫进入执行，反转映射被点名拒绝。边界：它能抓"缓存按别的 A/B 对应重建"，
  **抓不住 Hi4D 跟踪本身把人标错**——那需要外观级证据（管线已有逐人 arcface/face_dino/hand_dino reference）。
- 现有 pilot 只有 2 条条件且 `left_actor=A`，全量门对它们 `problems_new` 与 `problems_old` 同时为空
  —— 旧顺序对这两对恰好也对，**此前 pilot 出图不必推翻**。但 `data/selection.json` 内嵌的 `bank_record`
  没有 `left_actor`，装配器现在按设计拒绝它：**换库后必须先用 v3 库重新生成 selection 再装配**。
- 链路每段都用**出厂函数本体**在隔离根跑通（`probe_lock_chain.py` 跑真 `lock()`：净化后的行仍过
  sha 指纹门、生成的 selection 带 `left_actor`、两条 `left_actor=B` 样本被顺序不变量接受且文本门为空，
  test 切片里可用被 purge 改过的行 113 条；`probe_pixel_proof.py` 跑真 `promote('hi4d')`：装配成功且
  声明守卫生效）。合成为 `build_v3_pilot.py`：新建带日期的 pilot 根、只读输入符号链接、把两个脚本的
  `HROOT`/`cases` 打成指向新根的副本，前置条件硬拦（v3 train bank 存在 + `PURGE_EXIT=0` + `GATE_EXIT=0`
  + 目标目录不存在），今天 dry run 如实报 NOT READY。**train 跑完、净化、门绿之后，装配 pilot 要再点一次头。**
  探针第一版挑到了两条*没被 purge 改过*的行，等于没测"重算 sha 能否过指纹门"，改成强制优先挑 `text_purge`
  行才真正测到——又是一次"按调用方真实数据形状测分支"。
- 训练接不上是事实：`finish_v3.sh`（setsid 分离）在 run 结束后自动 purge + 全量门，
  日志 `v3_plan_a/logs/finisher.log`；**净化前 v3 库不要接训练**。
- 自动化尾巴现在是**两段看门狗**（都已挂上，互不覆盖）：stage1 = purge + 门；
  stage2 = 净化后污染扫描 + `scripts/write_final_verdict.py` 汇总成
  **`v3_plan_a/report/FINAL_20261028.json`**（含 `VERDICT`、四个退出码、门与扫描的关键数字）。
  下次进来先读这个文件，别从头重推。判据是"缺报告即 MISSING，绝不把没跑当成功"，
  两侧都验过：真库当前报 `BANK NOT READY`（退出 1），合成 scratch 树报 `BANK READY`（退出 0）。
  stage2 用**独立进程**加，不去改正在被 bash 惰性读取的 `finish_v3.sh`（改在跑的文件可能损坏它）。
- 测试从 12 增至 **16 passed**（区域化侧别、反向断言仍为硬失败、颜色绑 `<image3>` 算契约问题而绑
  `<image2>` 不算）。
- 抓到一处**跨层口径不一致**（报告 §2.3）：`MIN_RESOLVABLE_GAP_PX=20` 是绝对像素，但 bank 侧量 512 宽
  预处理掩码、装配器量 940 宽原始 seg 掩码，同一常量两侧差 **1.84 倍** —— 36 条 `side_ambiguous`
  边界样本装配器会判成可解析。已改成宽度占比 `20/512=3.9%`（bank 侧宽度相同故判定不变，装配侧收紧）。
  别写成"尺度不变"：512² 预处理是非等比裁剪，同一对人在两种宽度下占比仍差 2.5 个百分点。
  顺带 `mask_geometry` 接受 `str` 与 `{'path':...}` 两种形态（这条树里两种都有，我一次内联探针把 dict
  原样传进去，报的是"拿 dict 的 repr 当文件名"）。
- 下游消费端也验过：`probe_condition_loader.py` 把 `promote()` 产出的条件按字节 sha 交给出厂
  `conditioning.read_condition`，两条全部 `LOADER OK`。至此 `v3 bank --purge--> lock() --> selection.json
  --> promote --> *_qwen.json --> read_condition` 第一次由出厂代码整条跑通，且每段都配了反向探针。
- 我这轮造的坑（写给下一个读代码的人）：① 首版全量扫描读不存在的 `record['prompt']` 字段，
  于是颜色/像素/残留齐刷刷报 0；② `prompt_side_claim` 的 ±140 字符窗口够到下一个人的子句，
  70% 假阳性，而且同一逻辑被硬门共用，等于**旧门对真正的反向断言是半盲的**；
  ③ 校验脚本把基线指到 v2 旧树 `records/` 而非 `v3_plan_a/records/`，报出"原始输出被改 294 条"的假回归。

---

## 8. 2026-10-29 v4：逐人单骨架重写，修“人物动作张冠李戴”

v3 的顺序门只证明 `<image3>` 喂的是源图左侧那人，不证明正文描述的是这个人。逐图复核在
72 面板抓到 10 例、48 面板抓到 2 例（两例全在 `is_crossed`），形态是“把 A 的肢体写到 B 名下”
与“照抄源图动作”。v4 把输入拆到最小：每次只喂一个人的目标骨架 + 同一组关键点量出的事实表；
人物 1/2 由代码按 `left_actor` 拼装；互动（换位、接触、哪只手到哪个部位）全部由关键点计算。

**第一个坑：npy 是 SMPL-24，不是 DWPose-18。** `processed_512_1500/.../{A,B}_npy` 实际是
24×4（`u/v/camera_Z/1`；v4当时误读第三列为confidence，2026-10-30已由官方重投影更正），pelvis/hips/knees/ankles/neck/head/shoulders/elbows/wrists/hands；
按旧索引读肩宽只有 6–12 px，按 SMPL-24 读才对上骨架 PNG 的白像素 bbox。本轮所有测量都据此重写。

产物在 `v4_per_person/`（v2/v3 原样保留），详见该目录 README。实测：

- 3,000 次逐人调用（1,500 目标 × 2 人）：2,992 ok、8 条字段级问题（0.27%）、0 失败、0 全模板回退；
  8 条都是“头部写了 2D 关键点支撑不了的转动”，已用测量模板替换。
- 最终库 6,558 行（train 5,358 / val 600 / test 600），42 条 train `side_ambiguous` 剔除。
  顺序门 `NEW_order_failures=0`、`colour_contract_records=0`、`coverage_shortfall=0`；
  旧顺序仍失败 2,972 行。污染扫描六类全 0。总判定 `report/FINAL_20261029.json` = **READY**。
- 文本 287–347 词（中位 308）。接触是骨架空间陈述（“In the target skeletons, …”），不是 3D 断言。
- “crossed/across”单独复核：1,831 条唯一手臂子句声称交叉，1,192 条（65.1%）在肩轴投影上
  未越过对侧肩（余量 <0.2 肩宽），装配时替换为测量模板；639 条保留。行级 repair 计数是被
  目标帧复用放大的，不能当比例。
- 测试 `tests/test_hi4d_per_person_rewrite.py` **12 passed**：SMPL-24 索引、`left_actor` 归属、
  越肩余量正反例、数字清洗、方向/腿型冲突、体重措辞清洗、模板可用性。
- 下游 `scripts/data/prepare_qwen21_fixedpair_v5.py` 已由 `scripts/switch_to_v4_bank.py
  --apply --confirm-switch` 指向 v4（schema pin `_v4`）；两对固定 pair 通过 sha/顺序/文本门。
  **未**重跑训练或出图；换库要新建带日期的 pilot 根，别在现役 pilot 里跑 `lock()`。

工具：`scripts/pe_rewrite_hi4d_per_person_v4.py`（facts / describe / assemble / qc）、
`scripts/switch_to_v4_bank.py`、`scripts/write_v4_verdict.py`；逐条证据在
`v4_per_person/report/gate_v4/`、`v4_per_person/report/contamination_v4/`、`v4_per_person/qc/`。

