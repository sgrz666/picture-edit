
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
- 未做（等点头）：按新模板重跑 6,600 条以清掉存量污染（约 50 分钟，占共用 GPU）；
  全量条件数据尚未装配，届时会自动带上正确顺序。
