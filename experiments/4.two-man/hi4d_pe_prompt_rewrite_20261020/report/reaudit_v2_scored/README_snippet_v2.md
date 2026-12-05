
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

**整改新引入的污染**：QC 数值被写进指令——字面像素数值 **2,480 条（37.6%）**、
回显自身 `min_keypoint_distance`（`at a distance of 3.3 pixels`）**288 条**、
硬否定 `no physical contact / no hug / remain separated` **2,820 条（42.7%）**，
其中 **1,270 条实测骨架最近点 ≤16 px 是接触的**（496 条 ≤5 px）。
另有 113 条 `matching the skeleton geometry exactly` 元断言；134 条交叉对子里
87 条说明正确、47 条未提及、0 条写反，另有 8 条未交叉却写 "crossed"。

**你自己的审查脚本不能当放行依据**：`audit_v2_geometry_and_contact.py` 的左右这项是
`left_actor`（流水线用源帧掩码写的）vs 同一批掩码 ⇒ 恒等，且**从不读提示词文本、
从不核对实际喂进 `<image3>` 的是哪张图**，所以它报 `6600/6600 correct`；
接触这项跳过 20–50 px 档、`≤20 px` 分支不看正文；泄漏打印把比例硬编码成 `(0.00%)`。

**另一处会直接抛错**：`prepare_qwen21_fixedpair_v5.py:46` 仍钉 `plan_a_v1`，
只读复现确认两条被钉 pair 都 `schema_ok=False -> would RAISE`，`selection.json` 的 sha 也已失效。
现在还没炸是因为全量条件数据尚未装配（`geometry_v3_v3/pairs.jsonl` 只有 2 行）——
**趁还没装配，把槽位顺序按 `left_actor` 改掉是代价最低的时刻。**
