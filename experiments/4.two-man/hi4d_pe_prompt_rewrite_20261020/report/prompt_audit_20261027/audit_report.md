# Hi4D 全量数据集最终提示词逐条审查 (2026-10-27)

审查对象：`prompts/hi4d_{split}_prompts_v2.jsonl` 的 `compiled_prompt_inference`（`prompts/` 目录内 v1/v2/test.jsonl 三份 md5 相同；训练侧 `scripts/data/prepare_qwen21_fixedpair_v5.py` 读的正是这一份）。
条目 6600，与配对清单 join 失败 0。

## 一、左右归属：几何真值 vs 提示词断言

几何真值由三种独立量法交叉核对（逐人关键点 npy、逐人分割掩码、实际渲染的骨架 PNG），三者不一致的条目见 `side_measures_disagree`。

| 判定 | 数量 | 占比 |
|---|---|---|
| ambiguous | 2161 | 32.7% |
| WRONG_swapped | 892 | 13.5% |
| ok | 889 | 13.5% |
| wrong_reversed | 871 | 13.2% |
| internally_contradictory | 687 | 10.4% |
| wrong_template_only | 599 | 9.1% |
| ok_silent | 501 | 7.6% |

几何分布：image3_is_left=3506, image3_is_right=3094

### 按 split

- test: WRONG_swapped=170, ambiguous=165, internally_contradictory=96, ok=18, ok_silent=16, wrong_reversed=33, wrong_template_only=102
- train: WRONG_swapped=647, ambiguous=1817, internally_contradictory=553, ok=748, ok_silent=400, wrong_reversed=764, wrong_template_only=471
- val: WRONG_swapped=75, ambiguous=179, internally_contradictory=38, ok=123, ok_silent=85, wrong_reversed=74, wrong_template_only=26

### 按动作族

| family | n | image3 实为左侧 | image3 实为右侧 | WRONG_swapped | ambiguous | internally_contradictory | ok | ok_silent | wrong_reversed | wrong_template_only |
|---|---|---|---|---|---|---|---|---|---|---|
| argue | 300 | 0 | 300 | 98 | 103 | 52 | 0 | 0 | 0 | 47 |
| backhug | 100 | 0 | 100 | 35 | 19 | 15 | 0 | 0 | 0 | 31 |
| basketball | 100 | 100 | 0 | 0 | 12 | 0 | 38 | 43 | 7 | 0 |
| bend | 300 | 6 | 294 | 50 | 50 | 64 | 2 | 3 | 0 | 131 |
| dance | 800 | 400 | 400 | 102 | 296 | 79 | 80 | 47 | 124 | 72 |
| fight | 700 | 300 | 400 | 150 | 241 | 101 | 99 | 24 | 50 | 35 |
| game | 100 | 100 | 0 | 0 | 35 | 0 | 27 | 12 | 26 | 0 |
| highfive | 300 | 300 | 0 | 0 | 131 | 0 | 64 | 17 | 88 | 0 |
| hug | 1400 | 1000 | 400 | 112 | 445 | 93 | 187 | 187 | 280 | 96 |
| jump | 300 | 0 | 300 | 92 | 89 | 71 | 0 | 0 | 0 | 48 |
| kiss | 100 | 100 | 0 | 0 | 32 | 0 | 27 | 12 | 29 | 0 |
| pose | 100 | 0 | 100 | 36 | 36 | 13 | 0 | 0 | 0 | 15 |
| taichi | 100 | 0 | 100 | 29 | 32 | 23 | 0 | 0 | 0 | 16 |
| talk | 1800 | 1200 | 600 | 144 | 620 | 163 | 365 | 156 | 267 | 85 |
| yoga | 100 | 0 | 100 | 44 | 20 | 13 | 0 | 0 | 0 | 23 |

## 二、注入模板（提示词里非模型生成的固定句）

| 模板 | 命中条目 |
|---|---|
| T10_no_skeleton_render | 0 |
| T11_no_guide_appearance | 6600 |
| T12_no_render_skeleton | 0 |
| T1_edit_two_existing | 6600 |
| T2_image1_supplies | 0 |
| T3_image2_is | 0 |
| T4_image3_person1 | 0 |
| T5_image4_person2 | 0 |
| T6_no_swap | 0 |
| T7_false_premise | 6600 |
| T8_repose_header | 6600 |
| T9_preserve_source | 0 |

## 三、文本契约缺陷

| 缺陷 | 全量命中 | 示例 |
|---|---|---|
| target_photograph | 63 | 15 |
| target_word_bare | 976 | 15 |
| guide_color | 2 | 2 |
| third_person | 9 | 9 |
| pe_scaffolding | 10 | 10 |
| reasoning_leak | 7 | 7 |
| image5 | 0 | 0 |
| action_not_described | 3302 | 15 |
| word_count_out_of_range | 28 | 15 |
| side_swapped | 892 | 15 |
| false_premise_template | 6600 | 0 |

### target_word_bare

- {"pair_id": "test_pair00_hug00_cam4_000026_000075", "family": "hug", "snippet": "n pair defined by <image2>, <image3>, and <image4>, filling the target pose slot with the source interaction topology. Person 1 (l"}
- {"pair_id": "test_pair00_hug00_cam4_000026_000081", "family": "hug", "snippet": "approach each other within close interaction distance as in the target configuration. Preserve both individuals' facial identities"}
- {"pair_id": "test_pair00_hug00_cam4_000067_000079", "family": "hug", "snippet": "he two skeletons in <image2>, <image3>, <image4>, following the target pose layout in <image2>. Person 1 (<image3>) stands on the "}
- {"pair_id": "test_pair00_hug00_cam4_000067_000084", "family": "hug", "snippet": "Transfer the mutual interaction from <image1> onto the target pose configuration defined by the skeletons in <image2>, <i"}
- {"pair_id": "test_pair00_hug00_cam4_000067_000097", "family": "hug", "snippet": " only the interaction geometry from the source photo toward the target configuration. Person 1 (<image3>, the person on the left i"}
- {"pair_id": "test_pair00_hug00_cam4_000067_000100", "family": "hug", "snippet": "ology defined by <image2>, <image3>, and <image4>, matching the target pose configuration. Person 1 (<image3>) stands facing right"}
- {"pair_id": "test_pair00_hug00_cam4_000067_000104", "family": "hug", "snippet": "gainst Person 1's side, reproducing the contact topology of the target skeletons exactly. Preserve both individuals' facial identi"}
- {"pair_id": "test_pair00_hug00_cam4_000067_000108", "family": "hug", "snippet": "Transfer the mutual embrace interaction from <image1> onto the target pose defined by skeletons <image2>, <image3>, <image4>. Per"}
- {"pair_id": "test_pair00_hug00_cam4_000067_000112", "family": "hug", "snippet": "iguration defined by <image2>, <image3>, <image4>, matching the target embrace pose. Person 1 (<image3>) stands upright facing rig"}
- {"pair_id": "test_pair00_hug00_cam4_000067_000137", "family": "hug", "snippet": "age2>, the isolated skeletons in <image3> and <image4>, and the target pose shown from the target interaction. Preserve both indiv"}
- {"pair_id": "test_pair00_hug00_cam4_000067_000142", "family": "hug", "snippet": "ayout defined by <image2>, <image3> and <image4>, producing the target pose configuration. Person 1 (the left figure in <image1>, "}
- {"pair_id": "test_pair00_hug00_cam4_000067_000150", "family": "hug", "snippet": " a mutual embrace with heads tilted toward each other as in the target configuration. Preserve both individuals' facial identities"}
- {"pair_id": "test_pair00_hug00_cam4_000109_000050", "family": "hug", "snippet": "g the slot-filling contract using the target interaction as the target pose reference without mentioning it. Person 1 (<image3>, l"}
- {"pair_id": "test_pair00_hug00_cam4_000109_000051", "family": "hug", "snippet": "image3>, and <image4>, using the target interaction only as the target pose reference. Person 1 (<image3>) stands upright facing r"}
- {"pair_id": "test_pair00_hug00_cam4_000109_000054", "family": "hug", "snippet": "nto the person skeletons in <image3> and <image4>, matching the target pose layout in <image2>. Person 1 (<image3>) stands facing "}

### action_not_described

- {"pair_id": "test_pair00_hug00_cam4_000026_000075", "family": "hug", "action": "hug00"}
- {"pair_id": "test_pair00_hug00_cam4_000026_000076", "family": "hug", "action": "hug00"}
- {"pair_id": "test_pair00_hug00_cam4_000026_000081", "family": "hug", "action": "hug00"}
- {"pair_id": "test_pair00_hug00_cam4_000067_000075", "family": "hug", "action": "hug00"}
- {"pair_id": "test_pair00_hug00_cam4_000067_000076", "family": "hug", "action": "hug00"}
- {"pair_id": "test_pair00_hug00_cam4_000067_000079", "family": "hug", "action": "hug00"}
- {"pair_id": "test_pair00_hug00_cam4_000067_000114", "family": "hug", "action": "hug00"}
- {"pair_id": "test_pair00_hug00_cam4_000067_000120", "family": "hug", "action": "hug00"}
- {"pair_id": "test_pair00_hug00_cam4_000109_000034", "family": "hug", "action": "hug00"}
- {"pair_id": "test_pair00_hug00_cam4_000109_000042", "family": "hug", "action": "hug00"}
- {"pair_id": "test_pair00_hug00_cam4_000109_000043", "family": "hug", "action": "hug00"}
- {"pair_id": "test_pair00_hug00_cam4_000109_000046", "family": "hug", "action": "hug00"}
- {"pair_id": "test_pair00_hug00_cam4_000109_000050", "family": "hug", "action": "hug00"}
- {"pair_id": "test_pair00_hug00_cam4_000109_000056", "family": "hug", "action": "hug00"}
- {"pair_id": "test_pair00_hug00_cam4_000109_000059", "family": "hug", "action": "hug00"}

### side_swapped

- {"pair_id": "test_pair00_hug00_cam4_000026_000076", "family": "hug", "left_target": "B", "left_source": "B", "snippets": [" interaction topology defined by the skeletons in <image2>, <image3>, and <image4>, transferring only the interaction geometry a", "sferring only the interaction geometry and limb kinematics. Person 1 (the man on the left in <image1>, matching the skeleton in "]}
- {"pair_id": "test_pair00_hug00_cam4_000026_000079", "family": "hug", "left_target": "B", "left_source": "B", "snippets": ["mutual interaction topology from the skeletons in <image2>, <image3>, and <image4> and apply it to the two people in <image1>, r", "n shown from the target interaction without referencing it. Person 1 (the man on the left in <image1>, matching the left skeleto"]}
- {"pair_id": "test_pair00_hug00_cam4_000026_000092", "family": "hug", "left_target": "B", "left_source": "B", "snippets": ["l embrace interaction defined by the skeletons in <image2>, <image3>, <image4>. Person 1 (the male on the left, referencing <ima", "n defined by the skeletons in <image2>, <image3>, <image4>. Person 1 (the male on the left, referencing <image3>) turns his body"]}
- {"pair_id": "test_pair00_hug00_cam4_000026_000095", "family": "hug", "left_target": "B", "left_source": "B", "snippets": ["e interaction defined by the skeleton topology in <image2>, <image3>, and <image4>, transferring only the interaction geometry a", "sferring only the interaction geometry and limb kinematics. Person 1 (<image3>, the left person in <image1>) leans forward with "]}
- {"pair_id": "test_pair00_hug00_cam4_000026_000100", "family": "hug", "left_target": "B", "left_source": "B", "snippets": ["dual-person pose configuration shown in skeletons <image2>, <image3>, <image4> onto the two people of <image1>, transferring per", "e3>, <image4> onto the two people of <image1>, transferring person 1's isolated kinematics from <image3> and person 2's isolated"]}
- {"pair_id": "test_pair00_hug00_cam4_000026_000108", "family": "hug", "left_target": "B", "left_source": "B", "snippets": ["<image1> onto the two skeleton figures defined by <image2>, <image3>, and <image4>. Person 1 (left figure in <image3>) leans for", "eleton figures defined by <image2>, <image3>, and <image4>. Person 1 (left figure in <image3>) leans forward with a bent torso, "]}
- {"pair_id": "test_pair00_hug00_cam4_000026_000112", "family": "hug", "left_target": "B", "left_source": "B", "snippets": ["action topology from the dual-person skeletons in <image2>, <image3>, and <image4> and apply it to the two people in <image1>. P", ">, and <image4> and apply it to the two people in <image1>. Person 1 (the man on the left in <image3>) turns his body toward Per"]}
- {"pair_id": "test_pair00_hug00_cam4_000026_000117", "family": "hug", "left_target": "B", "left_source": "B", "snippets": ["Person 1 (the man on the left in <image1>, referencing his isolated ", " the left in <image1>, referencing his isolated skeleton in <image3>) turns his body toward person 2, tilts his head toward her,"]}
- {"pair_id": "test_pair00_hug00_cam4_000026_000137", "family": "hug", "left_target": "B", "left_source": "B", "snippets": ["1> following the dual-person skeleton topology in <image2>, <image3>, <image4>. Person 1 (the man on the left in <image3>) turns", "l-person skeleton topology in <image2>, <image3>, <image4>. Person 1 (the man on the left in <image3>) turns his body toward per"]}
- {"pair_id": "test_pair00_hug00_cam4_000026_000145", "family": "hug", "left_target": "B", "left_source": "B", "snippets": ["Person 1 (the man on the left in <image1>, matching the left skeleto", " man on the left in <image1>, matching the left skeleton in <image3>) turns his body toward person 2, tilts his head down toward"]}
- {"pair_id": "test_pair00_hug00_cam4_000026_000147", "family": "hug", "left_target": "B", "left_source": "B", "snippets": ["ning into each other with torsos tilted toward one another. Person 1 (the man on the left in <image1>, referenced via skeleton <", "1 (the man on the left in <image1>, referenced via skeleton <image3>) stands with his body angled toward person 2, head tilted d"]}
- {"pair_id": "test_pair00_hug00_cam4_000026_000150", "family": "hug", "left_target": "B", "left_source": "B", "snippets": ["Person 1 (left, from <image3>) bends forward with torso tilted towar", "Person 1 (left, from <image3>) bends forward with torso tilted toward Person 2, head lowe"]}
- {"pair_id": "test_pair00_hug00_cam4_000067_000079", "family": "hug", "left_target": "B", "left_source": "B", "snippets": ["teraction from <image1> onto the two skeletons in <image2>, <image3>, <image4>, following the target pose layout in <image2>. Pe", "3>, <image4>, following the target pose layout in <image2>. Person 1 (<image3>) stands on the left in a slight forward lean with"]}
- {"pair_id": "test_pair00_hug00_cam4_000067_000097", "family": "hug", "left_target": "B", "left_source": "B", "snippets": [" interaction topology defined by the skeletons in <image2>, <image3>, <image4>, transferring only the interaction geometry from ", "etry from the source photo toward the target configuration. Person 1 (<image3>, the person on the left in <image1>) tilts his he"]}
- {"pair_id": "test_pair00_hug00_cam4_000067_000126", "family": "hug", "left_target": "B", "left_source": "B", "snippets": ["brace interaction shown in the skeleton reference <image2>, <image3>, and <image4>. Person 1 (the person on the left in <image1>", "in the skeleton reference <image2>, <image3>, and <image4>. Person 1 (the person on the left in <image1>, referencing skeleton <"]}

### target_photograph

- {"pair_id": "test_pair00_taichi00_cam4_000069_000016", "family": "taichi", "snippet": "e2>, <image3>, <image4> using the target interaction as the target reference pose. Person 1 (left skeleton in <image3>) stands facing ri"}
- {"pair_id": "test_pair02_dance02_cam4_000104_000145", "family": "dance", "snippet": "nd <image4>, transferring only the pose kinematics from the target reference photograph conceptually represented by those skeletons. Per"}
- {"pair_id": "test_pair02_pose02_cam52_000057_000110", "family": "pose", "snippet": "e4>, and render the result as a new photograph matching the target reference pose layout. Person 1 (left skeleton <image3>) stands facin"}
- {"pair_id": "val_pair22_hug22_cam4_000067_000009", "family": "hug", "snippet": "e3>, and <image4>, using the target interaction only as the target reference for the resulting photo. The mutual interaction is a close "}
- {"pair_id": "val_pair28_dance28_cam4_000081_000001", "family": "dance", "snippet": "e3>, <image4>, transferring only the pose geometry from the target reference photograph. Person 1 (<image3>, the shorter person on the l"}
- {"pair_id": "train_pair01_fight01_cam52_000008_000044", "family": "fight", "snippet": "mage4>, transferring only the interaction geometry from the target reference pose. The two men stand close together facing each other in"}
- {"pair_id": "train_pair01_fight01_cam52_000015_000062", "family": "fight", "snippet": ">, <image4>, and render it as a new photograph matching the target reference pose layout. Person 1 (<image3>) stands in a forward-leanin"}
- {"pair_id": "train_pair01_fight01_cam52_000015_000078", "family": "fight", "snippet": "the skeletons in <image2>, <image3>, <image4>, matching the target reference photo's arrangement. Person 1 (from <image3>, the left pers"}
- {"pair_id": "train_pair01_fight01_cam52_000048_000002", "family": "fight", "snippet": "wo skeletons in <image2>, <image3>, and <image4>, using the target reference photograph as the final pose ground truth. Person 1 (left s"}
- {"pair_id": "train_pair01_fight01_cam52_000080_000038", "family": "fight", "snippet": " <image3> and <image4>, and match the resulting pose to the target reference photograph. Person 1 (the skeleton in <image3>) leans forwa"}
- {"pair_id": "train_pair01_hug01_cam4_000006_000092", "family": "hug", "snippet": "the skeletons in <image2>, <image3>, <image4>, matching the target reference photograph. Person 1 (left man, blue shirt) turns his body "}
- {"pair_id": "train_pair01_hug01_cam4_000024_000045", "family": "hug", "snippet": "instruction says: \"NEVER mention the target interaction or 'target photograph' or 'target image'. Refer only to <image1>, <image2>, <imag"}
- {"pair_id": "train_pair01_hug01_cam4_000107_000080", "family": "hug", "snippet": "nfiguration, contact topology, and limb kinematics onto the target reference photograph the target interaction, re-posing both people so"}
- {"pair_id": "train_pair01_hug01_cam4_000125_000112", "family": "hug", "snippet": "d person 2's isolated skeleton in <image4>, as posed in the target reference photograph. Person 1 (left skeleton in <image3>) faces righ"}
- {"pair_id": "train_pair01_talk01_cam16_000030_000049", "family": "talk", "snippet": "ransferring only the pose and interaction geometry from the target reference. Person 1 (the man in the blue T-shirt and red shorts, left"}

### word_count_out_of_range

- {"pair_id": "test_pair00_taichi00_cam4_000069_000046", "words": 127}
- {"pair_id": "test_pair00_yoga00_cam4_000001_000126", "words": 141}
- {"pair_id": "test_pair00_yoga00_cam4_000140_000052", "words": 132}
- {"pair_id": "test_pair02_dance02_cam4_000011_000085", "words": 131}
- {"pair_id": "val_pair22_hug22_cam4_000034_000005", "words": 353}
- {"pair_id": "val_pair28_basketball28_cam4_000005_000073", "words": 124}
- {"pair_id": "val_pair28_dance28_cam4_000001_000036", "words": 352}
- {"pair_id": "train_pair01_hug01_cam4_000024_000045", "words": 457}
- {"pair_id": "train_pair01_hug01_cam4_000076_000006", "words": 127}
- {"pair_id": "train_pair01_talk01_cam16_000095_000060", "words": 122}
- {"pair_id": "train_pair09_hug09_cam28_000013_000088", "words": 418}
- {"pair_id": "train_pair09_hug09_cam28_000033_000001", "words": 370}
- {"pair_id": "train_pair09_talk09_cam76_000047_000014", "words": 120}
- {"pair_id": "train_pair09_talk09_cam76_000075_000031", "words": 137}
- {"pair_id": "train_pair10_argue10_cam52_000111_000088", "words": 146}

### guide_color

- {"pair_id": "val_pair22_kiss22_cam4_000080_000022", "family": "kiss", "snippet": "sonal distance with hands in direct contact, exactly as the colored skeleton lines in <image2> connect the two figures' arms at the ches"}
- {"pair_id": "train_pair16_hug16_cam4_000120_000030", "family": "hug", "snippet": "mutual embrace with intertwined arm topology exactly as the colored skeleton lines in <image2> connect the two figures. Preserve both in"}

### pe_scaffolding

- {"pair_id": "train_pair01_hug01_cam4_000024_000045", "family": "hug", "snippet": "{\"rewritten_prompt\": \"Transfer the dual-person interaction from <image1> onto "}
- {"pair_id": "train_pair01_hug01_cam4_000107_000016", "family": "hug", "snippet": "{\"rewritten_prompt\": \"Transfer the mutual embrace interaction from <image1> on"}
- {"pair_id": "train_pair10_dance10_cam4_000015_000164", "family": "dance", "snippet": "n-screen studio background and all clothing details. Output wh_ratio follows <image1>. Preserve both individuals' facial identit"}
- {"pair_id": "train_pair10_talk10_cam16_000058_000112", "family": "talk", "snippet": "{\"rewritten_prompt\": \"Transfer the dual-person interaction from <image1> onto "}
- {"pair_id": "train_pair12_highfive12_cam4_000140_000019", "family": "highfive", "snippet": "{\"rewritten_prompt\": \"Transfer the dual-person interaction from <image1> onto "}
- {"pair_id": "train_pair12_highfive12_cam4_000140_000045", "family": "highfive", "snippet": "{\"rewritten_prompt\": \"Transfer the dual-person interaction pose from <image1> "}
- {"pair_id": "train_pair12_talk12_cam16_000044_000149", "family": "talk", "snippet": "{\"rewritten_prompt\": \"Transfer the mutual embrace interaction from <image1> on"}
- {"pair_id": "train_pair12_talk12_cam16_000097_000036", "family": "talk", "snippet": "{\"rewritten_prompt\": \"Extract from <image1> the mutual interaction topology an"}
- {"pair_id": "train_pair16_jump16_cam4_000087_000035", "family": "jump", "snippet": "{\"rewritten_prompt\": \"Transfer the two-person interaction from <image1> onto t"}
- {"pair_id": "train_pair16_talk16_cam16_000011_000073", "family": "talk", "snippet": "{\"rewritten_prompt\": \"Transfer the dual-person interaction pose from the sourc"}

### reasoning_leak

- {"pair_id": "train_pair01_hug01_cam4_000024_000045", "family": "hug", "snippet": "ge4>, matching the target pose configuration in <image1>... wait, I must not mention the target interaction. Let me carefully"}
- {"pair_id": "train_pair01_hug01_cam4_000107_000016", "family": "hug", "snippet": " <image4>, and render it in the target scene of <image1>... wait, I must not mention the target interaction. Let me re-read t"}
- {"pair_id": "train_pair10_talk10_cam16_000058_000112", "family": "talk", "snippet": "t matching the target interaction the target interaction... wait, must not mention the target interaction. Let me redo. Rewri"}
- {"pair_id": "train_pair12_highfive12_cam4_000140_000045", "family": "highfive", "snippet": "e2>, matching the target configuration shown in <image1>... wait, no, I can't mention the target interaction. Let me re-read."}
- {"pair_id": "train_pair12_talk12_cam16_000097_000036", "family": "talk", "snippet": "ology: person 1's extended right-side arm (his right arm... wait, careful) — let me re-check the skeleton orientation. In <im"}
- {"pair_id": "train_pair16_hug16_cam4_000030_000053", "family": "hug", "snippet": "ealized in the target interaction the target interaction... wait, I can't mention the target interaction. Let me redo this. O"}
- {"pair_id": "train_pair16_jump16_cam4_000087_000035", "family": "jump", "snippet": "nder the result in the style from the target interaction... wait, I can't mention the target interaction. Let me redo this. R"}

### third_person

- {"pair_id": "train_pair10_argue10_cam52_000080_000149", "family": "argue", "snippet": "ction kinematics from the source photograph <image1>, where a woman in a black top on the left and a man in a purple T-shirt on"}
- {"pair_id": "train_pair10_dance10_cam4_000073_000034", "family": "dance", "snippet": "ned by skeletons <image2>, <image3>, <image4>. In <image1>, a person in a purple T-shirt (person 1) stands facing a person in a "}
- {"pair_id": "train_pair12_highfive12_cam4_000140_000045", "family": "highfive", "snippet": "image1> shows two men on a green screen: person 1 (left) is a man with a beard, wearing a dark long-sleeve shirt and dark pan"}
- {"pair_id": "train_pair14_hug14_cam4_000041_000071", "family": "hug", "snippet": "In <image1>, a man and a woman stand facing each other in a close mutual embra"}
- {"pair_id": "train_pair14_hug14_cam4_000041_000091", "family": "hug", "snippet": "In <image1>, a man on the left and a woman on the right stand in mutual embrac"}
- {"pair_id": "train_pair14_hug14_cam4_000100_000048", "family": "hug", "snippet": "l interaction topology from the source photograph <image1> (a man on the left and a woman on the right facing each other, sta"}
- {"pair_id": "train_pair14_talk14_cam4_000041_000094", "family": "talk", "snippet": "ned by skeletons <image2>, <image3>, <image4>. In <image1>, a man on the left and a woman on the right face each other at clo"}
- {"pair_id": "train_pair14_talk14_cam4_000059_000029", "family": "talk", "snippet": "ction kinematics from the source photograph <image1>, where a man and a woman stand facing each other in a close embrace on a"}
- {"pair_id": "train_pair14_talk14_cam4_000089_000045", "family": "talk", "snippet": "In <image1>, a man in a dark polo shirt and a woman in a black sleeveless top "}

### 动作族词表覆盖（正文是否出现该族动作词）

| family | rated | missing | unrated |
|---|---|---|---|
| argue | 300 | 292 | 0 |
| backhug | 100 | 25 | 0 |
| basketball | 100 | 99 | 0 |
| bend | 300 | 0 | 0 |
| dance | 800 | 479 | 0 |
| fight | 700 | 579 | 0 |
| game | 100 | 78 | 0 |
| highfive | 300 | 64 | 0 |
| hug | 1400 | 307 | 0 |
| jump | 300 | 253 | 0 |
| kiss | 100 | 85 | 0 |
| pose | 100 | 0 | 0 |
| taichi | 100 | 1 | 0 |
| talk | 1800 | 1009 | 0 |
| yoga | 100 | 31 | 0 |
## 四、补充几何检查

```json
{
  "n": 6600,
  "bands": {
    "src_gap": {
      "gt_120px": 2686,
      "50_120px": 3244,
      "20_50px": 628,
      "lt_20px": 42
    },
    "src_iou": {
      "lt_0.05": 6600
    },
    "combined": {
      "both": 6600
    }
  },
  "src_gap_median": 109.0,
  "src_gap_p10": 49.4,
  "src_iou_median": 0.0,
  "src_iou_p90": 0.0,
  "by_family": {
    "hug": {
      "combined_both": 1400,
      "gap_gt_120px": 534,
      "gap_50_120px": 494,
      "gap_20_50px": 372
    },
    "taichi": {
      "combined_both": 100,
      "gap_gt_120px": 100
    },
    "yoga": {
      "combined_both": 100,
      "gap_gt_120px": 62,
      "gap_50_120px": 38
    },
    "backhug": {
      "combined_both": 100,
      "gap_50_120px": 42,
      "gap_20_50px": 58
    },
    "dance": {
      "combined_both": 800,
      "gap_50_120px": 577,
      "gap_20_50px": 42,
      "gap_gt_120px": 181
    },
    "pose": {
      "combined_both": 100,
      "gap_gt_120px": 42,
      "gap_50_120px": 58
    },
    "game": {
      "combined_both": 100,
      "gap_50_120px": 53,
      "gap_gt_120px": 47
    },
    "kiss": {
      "combined_both": 100,
      "gap_gt_120px": 63,
      "gap_50_120px": 37
    },
    "basketball": {
      "combined_both": 100,
      "gap_gt_120px": 40,
      "gap_20_50px": 18,
      "gap_50_120px": 42
    },
    "fight": {
      "combined_both": 700,
      "gap_gt_120px": 401,
      "gap_50_120px": 220,
      "gap_20_50px": 37,
      "gap_lt_20px": 42
    },
    "talk": {
      "combined_both": 1800,
      "gap_gt_120px": 680,
      "gap_50_120px": 1087,
      "gap_20_50px": 33
    },
    "bend": {
      "combined_both": 300,
      "gap_50_120px": 232,
      "gap_20_50px": 68
    },
    "argue": {
      "combined_both": 300,
      "gap_50_120px": 109,
      "gap_gt_120px": 191
    },
    "highfive": {
      "combined_both": 300,
      "gap_gt_120px": 300
    },
    "jump": {
      "combined_both": 300,
      "gap_gt_120px": 45,
      "gap_50_120px": 255
    }
  }
}
```

## 五、人工逐条复核材料

- 面板图：`panels/`（147 张，源图带 A/B 圈注 + 目标真值 + `<image3>`/`<image4>`/`<image2>` 骨架）
- 分批阅读材料：`review_batches/batch_*.json`（每批 24 条，按判定分层抽取）
