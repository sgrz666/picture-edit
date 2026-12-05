# Hi4D 全量数据集最终提示词逐条审查 (2026-10-27)

审查对象：`prompts/hi4d_{split}_prompts_v2.jsonl` 的 `compiled_prompt_inference`（`prompts/` 目录内 v1/v2/test.jsonl 三份 md5 相同；训练侧 `scripts/data/prepare_qwen21_fixedpair_v5.py` 读的正是这一份）。
条目 6600，与配对清单 join 失败 0。

## 一、左右归属：几何真值 vs 提示词断言

几何真值由三种独立量法交叉核对（逐人关键点 npy、逐人分割掩码、实际渲染的骨架 PNG），三者不一致的条目见 `side_measures_disagree`。

| 判定 | 数量 | 占比 |
|---|---|---|
| ambiguous | 2841 | 43.0% |
| ok | 1697 | 25.7% |
| WRONG_swapped | 1508 | 22.8% |
| wrong_reversed | 313 | 4.7% |
| body_correct | 241 | 3.7% |

几何分布：image3_is_left=3506, image3_is_right=3094

### 按 split

- test: WRONG_swapped=288, ambiguous=230, body_correct=30, ok=43, wrong_reversed=9
- train: WRONG_swapped=1112, ambiguous=2377, body_correct=197, ok=1439, wrong_reversed=275
- val: WRONG_swapped=108, ambiguous=234, body_correct=14, ok=215, wrong_reversed=29

### 按动作族

| family | n | image3 实为左侧 | image3 实为右侧 | WRONG_swapped | ambiguous | body_correct | ok | wrong_reversed |
|---|---|---|---|---|---|---|---|---|
| argue | 300 | 0 | 300 | 141 | 142 | 17 | 0 | 0 |
| backhug | 100 | 0 | 100 | 55 | 38 | 7 | 0 | 0 |
| basketball | 100 | 100 | 0 | 0 | 18 | 0 | 82 | 0 |
| bend | 300 | 6 | 294 | 63 | 183 | 48 | 5 | 1 |
| dance | 800 | 400 | 400 | 231 | 335 | 22 | 179 | 33 |
| fight | 700 | 300 | 400 | 227 | 273 | 22 | 160 | 18 |
| game | 100 | 100 | 0 | 0 | 51 | 0 | 43 | 6 |
| highfive | 300 | 300 | 0 | 0 | 142 | 0 | 133 | 25 |
| hug | 1400 | 1000 | 400 | 176 | 676 | 32 | 386 | 130 |
| jump | 300 | 0 | 300 | 137 | 147 | 16 | 0 | 0 |
| kiss | 100 | 100 | 0 | 0 | 47 | 0 | 47 | 6 |
| pose | 100 | 0 | 100 | 63 | 34 | 3 | 0 | 0 |
| taichi | 100 | 0 | 100 | 64 | 31 | 5 | 0 | 0 |
| talk | 1800 | 1200 | 600 | 293 | 690 | 61 | 662 | 94 |
| yoga | 100 | 0 | 100 | 58 | 34 | 8 | 0 | 0 |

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
| T7_false_premise | 0 |
| T8_repose_header | 6600 |
| T9_preserve_source | 0 |

## 三、文本契约缺陷

| 缺陷 | 全量命中 | 示例 |
|---|---|---|
| target_photograph | 59 | 15 |
| target_word_bare | 1788 | 15 |
| guide_color | 1252 | 15 |
| third_person | 22 | 15 |
| pe_scaffolding | 4 | 4 |
| reasoning_leak | 41 | 15 |
| image5 | 0 | 0 |
| action_not_described | 4427 | 15 |
| word_count_out_of_range | 716 | 15 |
| side_swapped | 1508 | 15 |
| false_premise_template | 0 | 0 |

### action_not_described

- {"pair_id": "test_pair00_hug00_cam4_000026_000072", "family": "hug", "action": "hug00"}
- {"pair_id": "test_pair00_hug00_cam4_000026_000076", "family": "hug", "action": "hug00"}
- {"pair_id": "test_pair00_hug00_cam4_000026_000089", "family": "hug", "action": "hug00"}
- {"pair_id": "test_pair00_hug00_cam4_000026_000092", "family": "hug", "action": "hug00"}
- {"pair_id": "test_pair00_hug00_cam4_000026_000101", "family": "hug", "action": "hug00"}
- {"pair_id": "test_pair00_hug00_cam4_000026_000112", "family": "hug", "action": "hug00"}
- {"pair_id": "test_pair00_hug00_cam4_000026_000117", "family": "hug", "action": "hug00"}
- {"pair_id": "test_pair00_hug00_cam4_000026_000120", "family": "hug", "action": "hug00"}
- {"pair_id": "test_pair00_hug00_cam4_000026_000125", "family": "hug", "action": "hug00"}
- {"pair_id": "test_pair00_hug00_cam4_000026_000126", "family": "hug", "action": "hug00"}
- {"pair_id": "test_pair00_hug00_cam4_000026_000133", "family": "hug", "action": "hug00"}
- {"pair_id": "test_pair00_hug00_cam4_000026_000134", "family": "hug", "action": "hug00"}
- {"pair_id": "test_pair00_hug00_cam4_000026_000142", "family": "hug", "action": "hug00"}
- {"pair_id": "test_pair00_hug00_cam4_000026_000145", "family": "hug", "action": "hug00"}
- {"pair_id": "test_pair00_hug00_cam4_000026_000147", "family": "hug", "action": "hug00"}

### side_swapped

- {"pair_id": "test_pair00_hug00_cam4_000026_000075", "family": "hug", "left_target": "B", "left_source": "B", "snippets": ["ge2> defines the combined dual-person spatial layout, while <image3> guides person 1 on the left in <image1> and <image4> guides", " combined dual-person spatial layout, while <image3> guides person 1 on the left in <image1> and <image4> guides person 2 on the"]}
- {"pair_id": "test_pair00_hug00_cam4_000026_000079", "family": "hug", "left_target": "B", "left_source": "B", "snippets": ["ge2> defines the combined dual-person spatial layout, while <image3> guides person 1 on the left in <image1> and <image4> guides", " combined dual-person spatial layout, while <image3> guides person 1 on the left in <image1> and <image4> guides person 2 on the"]}
- {"pair_id": "test_pair00_hug00_cam4_000026_000081", "family": "hug", "left_target": "B", "left_source": "B", "snippets": ["ge2> defines the combined dual-person spatial layout, while <image3> guides person 1 on the left in <image1> and <image4> guides", " combined dual-person spatial layout, while <image3> guides person 1 on the left in <image1> and <image4> guides person 2 on the"]}
- {"pair_id": "test_pair00_hug00_cam4_000026_000084", "family": "hug", "left_target": "B", "left_source": "B", "snippets": ["ge2> defines the combined dual-person spatial layout, while <image3> guides person 1 on the left in <image1> and <image4> guides", " combined dual-person spatial layout, while <image3> guides person 1 on the left in <image1> and <image4> guides person 2 on the"]}
- {"pair_id": "test_pair00_hug00_cam4_000026_000087", "family": "hug", "left_target": "B", "left_source": "B", "snippets": ["ge2> defines the combined dual-person spatial layout, while <image3> guides person 1 on the left in <image1> and <image4> guides", " combined dual-person spatial layout, while <image3> guides person 1 on the left in <image1> and <image4> guides person 2 on the"]}
- {"pair_id": "test_pair00_hug00_cam4_000026_000092", "family": "hug", "left_target": "B", "left_source": "B", "snippets": ["ge2> defines the combined dual-person spatial layout, while <image3> guides person 1 on the left in <image1> and <image4> guides", " combined dual-person spatial layout, while <image3> guides person 1 on the left in <image1> and <image4> guides person 2 on the"]}
- {"pair_id": "test_pair00_hug00_cam4_000026_000095", "family": "hug", "left_target": "B", "left_source": "B", "snippets": ["ge2> defines the combined dual-person spatial layout, while <image3> guides person 1 on the left in <image1> and <image4> guides", " combined dual-person spatial layout, while <image3> guides person 1 on the left in <image1> and <image4> guides person 2 on the"]}
- {"pair_id": "test_pair00_hug00_cam4_000026_000097", "family": "hug", "left_target": "B", "left_source": "B", "snippets": ["ge2> defines the combined dual-person spatial layout, while <image3> guides person 1 on the left in <image1> and <image4> guides", " combined dual-person spatial layout, while <image3> guides person 1 on the left in <image1> and <image4> guides person 2 on the"]}
- {"pair_id": "test_pair00_hug00_cam4_000026_000101", "family": "hug", "left_target": "B", "left_source": "B", "snippets": ["ge2> defines the combined dual-person spatial layout, while <image3> guides person 1 on the left in <image1> and <image4> guides", " combined dual-person spatial layout, while <image3> guides person 1 on the left in <image1> and <image4> guides person 2 on the"]}
- {"pair_id": "test_pair00_hug00_cam4_000026_000108", "family": "hug", "left_target": "B", "left_source": "B", "snippets": ["ge2> defines the combined dual-person spatial layout, while <image3> guides person 1 on the left in <image1> and <image4> guides", " combined dual-person spatial layout, while <image3> guides person 1 on the left in <image1> and <image4> guides person 2 on the"]}
- {"pair_id": "test_pair00_hug00_cam4_000026_000109", "family": "hug", "left_target": "B", "left_source": "B", "snippets": ["ge2> defines the combined dual-person spatial layout, while <image3> guides person 1 on the left in <image1> and <image4> guides", " combined dual-person spatial layout, while <image3> guides person 1 on the left in <image1> and <image4> guides person 2 on the"]}
- {"pair_id": "test_pair00_hug00_cam4_000026_000112", "family": "hug", "left_target": "B", "left_source": "B", "snippets": ["ge2> defines the combined dual-person spatial layout, while <image3> guides person 1 on the left in <image1> and <image4> guides", " combined dual-person spatial layout, while <image3> guides person 1 on the left in <image1> and <image4> guides person 2 on the"]}
- {"pair_id": "test_pair00_hug00_cam4_000026_000117", "family": "hug", "left_target": "B", "left_source": "B", "snippets": ["ge2> defines the combined dual-person spatial layout, while <image3> guides person 1 on the left in <image1> and <image4> guides", " combined dual-person spatial layout, while <image3> guides person 1 on the left in <image1> and <image4> guides person 2 on the"]}
- {"pair_id": "test_pair00_hug00_cam4_000026_000125", "family": "hug", "left_target": "B", "left_source": "B", "snippets": ["ge2> defines the combined dual-person spatial layout, while <image3> guides person 1 on the left in <image1> and <image4> guides", " combined dual-person spatial layout, while <image3> guides person 1 on the left in <image1> and <image4> guides person 2 on the"]}
- {"pair_id": "test_pair00_hug00_cam4_000026_000130", "family": "hug", "left_target": "B", "left_source": "B", "snippets": ["ge2> defines the combined dual-person spatial layout, while <image3> guides person 1 on the left in <image1> and <image4> guides", " combined dual-person spatial layout, while <image3> guides person 1 on the left in <image1> and <image4> guides person 2 on the"]}

### target_word_bare

- {"pair_id": "test_pair00_hug00_cam4_000026_000076", "family": "hug", "snippet": "e skeletons <image2>, <image3>, <image4>, transferring only the target pose kinematics and contact topology. Preserve both individ"}
- {"pair_id": "test_pair00_hug00_cam4_000026_000087", "family": "hug", "snippet": "the skeletons <image2>, <image3>, <image4>, extracting only the target kinematics. Person 1 (the left person in <image1>, matching"}
- {"pair_id": "test_pair00_hug00_cam4_000026_000104", "family": "hug", "snippet": " the mutual orientation and close interpersonal distance of the target skeletons. Preserve both individuals' facial identities, ha"}
- {"pair_id": "test_pair00_hug00_cam4_000026_000109", "family": "hug", "snippet": "ge1>. On <image1> (canvas), re-pose the two people to match the target dual-person skeleton configuration in <image2>, using <imag"}
- {"pair_id": "test_pair00_hug00_cam4_000026_000114", "family": "hug", "snippet": "t in <image1>. On <image1>, re-pose the two people to match the target dual-person skeleton configuration in <image2>, using the i"}
- {"pair_id": "test_pair00_hug00_cam4_000026_000126", "family": "hug", "snippet": "e skeletons <image2>, <image3>, <image4>, transferring only the target kinematics and contact topology, never copying the current "}
- {"pair_id": "test_pair00_hug00_cam4_000026_000133", "family": "hug", "snippet": "e skeletons <image2>, <image3>, <image4>, transferring only the target kinematics and contact topology. Person 1 (the left person "}
- {"pair_id": "test_pair00_hug00_cam4_000026_000141", "family": "hug", "snippet": "ontact at arm's reach (approximately 1.9 pixels distance in the target skeleton), with their extended hands touching each other an"}
- {"pair_id": "test_pair00_hug00_cam4_000026_000145", "family": "hug", "snippet": "e skeletons <image2>, <image3>, <image4>, transferring only the target kinematics and contact topology. Person 1 (the left person "}
- {"pair_id": "test_pair00_hug00_cam4_000026_000147", "family": "hug", "snippet": "e skeletons <image2>, <image3>, <image4>, transferring only the target kinematics and contact topology. Person 1 (left person in <"}
- {"pair_id": "test_pair00_hug00_cam4_000067_000075", "family": "hug", "snippet": "age1>. On <image1>, re-pose the two people to match exactly the target dual-person skeleton geometry in <image2>, using <image3> a"}
- {"pair_id": "test_pair00_hug00_cam4_000067_000079", "family": "hug", "snippet": "e skeletons <image2>, <image3>, <image4>, transferring only the target pose kinematics. Person 1 (left, referencing <image3>) stan"}
- {"pair_id": "test_pair00_hug00_cam4_000067_000087", "family": "hug", "snippet": "age3>, <image4>, replacing their current standing pose with the target pose while keeping Person 1 on the left and Person 2 on the"}
- {"pair_id": "test_pair00_hug00_cam4_000067_000095", "family": "hug", "snippet": "<image1>. On <image1>, re-pose the two people to match only the target kinematics encoded in the skeletons <image2>, <image3>, <im"}
- {"pair_id": "test_pair00_hug00_cam4_000067_000101", "family": "hug", "snippet": "t in <image1>. On <image1>, re-pose the two people to match the target dual-person skeleton geometry in <image2>, using <image3> a"}

### word_count_out_of_range

- {"pair_id": "test_pair00_hug00_cam4_000026_000076", "words": 130}
- {"pair_id": "test_pair00_hug00_cam4_000026_000089", "words": 131}
- {"pair_id": "test_pair00_hug00_cam4_000026_000120", "words": 128}
- {"pair_id": "test_pair00_hug00_cam4_000026_000122", "words": 135}
- {"pair_id": "test_pair00_hug00_cam4_000026_000137", "words": 127}
- {"pair_id": "test_pair00_hug00_cam4_000067_000084", "words": 120}
- {"pair_id": "test_pair00_hug00_cam4_000067_000092", "words": 134}
- {"pair_id": "test_pair00_hug00_cam4_000067_000108", "words": 131}
- {"pair_id": "test_pair00_hug00_cam4_000067_000112", "words": 134}
- {"pair_id": "test_pair00_hug00_cam4_000067_000141", "words": 129}
- {"pair_id": "test_pair00_hug00_cam4_000150_000034", "words": 133}
- {"pair_id": "test_pair00_taichi00_cam4_000003_000027", "words": 136}
- {"pair_id": "test_pair00_taichi00_cam4_000003_000029", "words": 131}
- {"pair_id": "test_pair00_taichi00_cam4_000003_000037", "words": 361}
- {"pair_id": "test_pair00_taichi00_cam4_000003_000098", "words": 126}

### guide_color

- {"pair_id": "test_pair00_hug00_cam4_000026_000108", "family": "hug", "snippet": "n. Person 1 (the left person in <image1>, referenced by the blue skeleton in <image3>) remains on the left side: body leaning forward"}
- {"pair_id": "test_pair00_hug00_cam4_000026_000126", "family": "hug", "snippet": "m <image1>. Person 1 (left person in <image1>, matching the blue skeleton in <image3>) remains on the left side, body angled toward t"}
- {"pair_id": "test_pair00_hug00_cam4_000067_000076", "family": "hug", "snippet": "Person 1 (the left person in <image1>, corresponding to the blue skeleton in <image3>) on the left side and Person 2 (the right perso"}
- {"pair_id": "test_pair00_hug00_cam4_000067_000104", "family": "hug", "snippet": "Person 1 (the left person in <image1>, corresponding to the blue skeleton in <image3>) stays on the left side, standing upright with "}
- {"pair_id": "test_pair00_hug00_cam4_000109_000035", "family": "hug", "snippet": "n. Person 1 (the left person in <image1>, referenced by the blue skeleton in <image3>) stands on the left side in an upright stance w"}
- {"pair_id": "test_pair00_hug00_cam4_000109_000039", "family": "hug", "snippet": "Person 1 (the left person in <image1>, corresponding to the blue skeleton in <image3>) stands on the left side in an upright, relaxed"}
- {"pair_id": "test_pair00_hug00_cam4_000109_000042", "family": "hug", "snippet": ">. Person 1 (the left person in <image1>, referenced by the blue skeleton in <image3>) stands on the left side in an upright stance w"}
- {"pair_id": "test_pair00_hug00_cam4_000109_000043", "family": "hug", "snippet": "n them. Person 1 (the left person in <image1>, matching the blue skeleton in <image3>) stands on the left side in an upright relaxed "}
- {"pair_id": "test_pair00_hug00_cam4_000109_000064", "family": "hug", "snippet": "y. Person 1 (the left person in <image1>, referenced by the blue skeleton in <image3>) stands on the left side in an upright relaxed "}
- {"pair_id": "test_pair00_hug00_cam4_000109_000072", "family": "hug", "snippet": ">. Person 1 (the left person in <image1>, referenced by the blue skeleton in <image3>) stands on the left side with legs apart in a s"}
- {"pair_id": "test_pair00_hug00_cam4_000150_000031", "family": "hug", "snippet": "m. Person 1 (the left person in <image1>, referenced by the blue skeleton in <image3>) remains on the left side, standing upright wit"}
- {"pair_id": "test_pair00_hug00_cam4_000150_000035", "family": "hug", "snippet": "Person 1 (the left person in <image1>, corresponding to the blue skeleton in <image3> and the left figure in <image2>) remains on the"}
- {"pair_id": "test_pair00_hug00_cam4_000150_000042", "family": "hug", "snippet": "1>. Person 1 (left person in <image1>, corresponding to the blue skeleton in <image3>) stands on the left side in an upright stance w"}
- {"pair_id": "test_pair00_hug00_cam4_000150_000050", "family": "hug", "snippet": "n. Person 1 (the left person in <image1>, referenced by the blue skeleton in <image3>) stands on the left side in an upright relaxed "}
- {"pair_id": "test_pair00_hug00_cam4_000150_000067", "family": "hug", "snippet": "n. Person 1 (the left person in <image1>, referenced by the blue skeleton in <image3>) remains on the left side, standing upright wit"}

### target_photograph

- {"pair_id": "test_pair00_yoga00_cam4_000001_000041", "family": "yoga", "snippet": "ay from the body. Legs in a stance. the target interaction: Target reference photo — two people seen from behind in the green studio, ar"}
- {"pair_id": "test_pair00_yoga00_cam4_000001_000117", "family": "yoga", "snippet": "nfiguration. Actually, looking from the target interaction (target reference photo, but I must not mention it), the two are in a back-to"}
- {"pair_id": "test_pair02_backhug02_cam64_000001_000050", "family": "backhug", "snippet": " hanging down, legs close together. the target interaction: Target reference photo (must not be mentioned in the rewritten prompt): show"}
- {"pair_id": "test_pair02_pose02_cam52_000011_000080", "family": "pose", "snippet": "ing at the raised-arm/hand region, 9.8 pixels apart per the ground truth): one arm raised and bent overhead with the hand meeting Pe"}
- {"pair_id": "val_pair28_basketball28_cam4_000005_000077", "family": "basketball", "snippet": "keleton of the right person from <image4> as the exact pose ground truth. Person 1 (left, from <image3>) stands with the torso leani"}
- {"pair_id": "val_pair28_dance28_cam4_000120_000042", "family": "dance", "snippet": " target interaction geometry. the target interaction is the target reference photo (but per the instructions, the target interaction mus"}
- {"pair_id": "train_pair01_fight01_cam52_000001_000055", "family": "fight", "snippet": "ection, the other arm hanging down. the target interaction: Target reference photo — the two men in contact: Person 1 (left, gray shirt)"}
- {"pair_id": "train_pair01_fight01_cam52_000001_000076", "family": "fight", "snippet": "d downward/forward toward Person 1. the target interaction: Target reference photograph showing the actual pose: Person 2 (blue shirt, r"}
- {"pair_id": "train_pair01_fight01_cam52_000001_000080", "family": "fight", "snippet": "sture, legs in a lunge-like stance. the target interaction: Target reference photo — Person 2 (blue shirt, red shorts) bent forward near"}
- {"pair_id": "train_pair01_hug01_cam4_000006_000051", "family": "hug", "snippet": "e skeletons in <image2>, <image3>, and <image4> as the only ground truth for the target pose, re-pose the two men from <image1> into"}
- {"pair_id": "train_pair01_hug01_cam4_000006_000093", "family": "hug", "snippet": "person, the other arm hanging down. the target interaction: Target reference photo — the two men hugging (embracing) in the green studio"}
- {"pair_id": "train_pair01_hug01_cam4_000024_000080", "family": "hug", "snippet": " one arm extended downward/outward. the target interaction: Target reference photo — the two men hugging/embracing in the green studio. "}
- {"pair_id": "train_pair01_hug01_cam4_000043_000089", "family": "hug", "snippet": "ward Person 1), the other arm down. the target interaction: Target reference photo — the two men hugging (embrace). But the instruction "}
- {"pair_id": "train_pair01_hug01_cam4_000107_000019", "family": "hug", "snippet": "'s isolated skeleton (right). the target interaction is the target reference photo showing the two standing apart facing each other. Goa"}
- {"pair_id": "train_pair01_hug01_cam4_000125_000038", "family": "hug", "snippet": "on, red) and <image4> (right person, blue) as the sole pose ground truth. Preserve both individuals' facial identities, hairstyles, "}

### reasoning_leak

- {"pair_id": "test_pair00_yoga00_cam4_000001_000041", "family": "yoga", "snippet": "een studio, arms extended outward, but per the instructions I must not mention the target interaction. Task: pose transfer — e"}
- {"pair_id": "test_pair00_yoga00_cam4_000001_000117", "family": "yoga", "snippet": "ng from the target interaction (target reference photo, but I must not mention it), the two are in a back-to-back squatting po"}
- {"pair_id": "test_pair02_backhug02_cam64_000001_000050", "family": "backhug", "snippet": "from the back with arms wrapped around the chest/shoulders. Wait, but the instruction says \"NEVER mention the target interact"}
- {"pair_id": "val_pair28_dance28_cam4_000120_000042", "family": "dance", "snippet": "et interaction but should not be referenced in the prompt). Wait, the instructions say \"NEVER mention the target interaction\""}
- {"pair_id": "train_pair01_fight01_cam52_000001_000055", "family": "fight", "snippet": "ouching near Person 2's shoulder. But per the instructions, I must not mention the target interaction. Task: pose transfer. Th"}
- {"pair_id": "train_pair01_fight01_cam52_000001_000076", "family": "fight", "snippet": "nstruction says never to mention the target interaction. So I must not refer to the target interaction in the rewritten prompt"}
- {"pair_id": "train_pair01_fight01_cam52_000001_000080", "family": "fight", "snippet": "t off the ground (one leg lifted), direct physical contact. Wait, but the instruction says: \"In the target pose, Person 1 (or"}
- {"pair_id": "train_pair01_fight01_cam52_000022_000053", "family": "fight", "snippet": "ntact at approximately 4.2 pixels of separation distance... wait, direct physical contact/touch means zero separation. Let me"}
- {"pair_id": "train_pair01_hug01_cam4_000006_000093", "family": "hug", "snippet": " (embracing) in the green studio. But per the instructions, I must not mention the target interaction. Task: Pose transfer. Th"}
- {"pair_id": "train_pair01_hug01_cam4_000024_000080", "family": "hug", "snippet": "ing/embracing in the green studio. But per the instruction, I must not mention the target interaction or \"target photograph\". "}
- {"pair_id": "train_pair01_hug01_cam4_000043_000089", "family": "hug", "snippet": "nstruction says never to mention the target interaction. So I must not reference the target interaction in the rewritten promp"}
- {"pair_id": "train_pair01_hug01_cam4_000125_000062", "family": "hug", "snippet": "e instructions say never to mention the target interaction. Wait, but the instruction says: \"Describe ONLY the target pose en"}
- {"pair_id": "train_pair01_hug01_cam4_000125_000093", "family": "hug", "snippet": " the target interaction or to copy the hug from <image1>... wait, actually the hug is from the target interaction, not in <im"}
- {"pair_id": "train_pair01_talk01_cam16_000030_000099", "family": "talk", "snippet": " instructions, we must not mention the target interaction). Wait, the instructions say: \"Never mention the target interaction"}
- {"pair_id": "train_pair01_talk01_cam16_000051_000121", "family": "talk", "snippet": "rm bent with the hand placed on Person 1's shoulder area... wait, but the target geometry says direct physical contact, 3.8 p"}

### third_person

- {"pair_id": "test_pair00_yoga00_cam4_000001_000117", "family": "yoga", "snippet": "isolated skeleton (left person in <image1>). Skeleton shows a person leaning forward, knees bent (squatting), one arm extended b"}
- {"pair_id": "val_pair28_dance28_cam4_000120_000042", "family": "dance", "snippet": "k: the source photo <image1> shows two people (on the left, a woman in a white T-shirt and gray pants; on the right, a man in a"}
- {"pair_id": "train_pair01_fight01_cam52_000001_000055", "family": "fight", "snippet": " with two people in a green-screen studio. Person 1 (left): a man with reddish-brown hair tied back, wearing a dark gray T-sh"}
- {"pair_id": "train_pair01_fight01_cam52_000001_000076", "family": "fight", "snippet": " with two people in a green-screen studio. Person 1 (left): a man with reddish-brown hair tied back, wearing a dark gray T-sh"}
- {"pair_id": "train_pair01_fight01_cam52_000001_000080", "family": "fight", "snippet": "eton: there's a forward-leaning figure (blue/red lines) and another figure behind. The skeleton shows direct physical contact. <image3"}
- {"pair_id": "train_pair01_hug01_cam4_000006_000093", "family": "hug", "snippet": "keleton of Person 1 (left person in image1). Skeleton shows a person with one arm bent upward (arm raised toward the other, hand"}
- {"pair_id": "train_pair01_hug01_cam4_000125_000093", "family": "hug", "snippet": "ded toward each other. <image3> (Person 1's skeleton) shows a person with one arm extended downward/outward and the other arm be"}
- {"pair_id": "train_pair09_hug09_cam28_000046_000002", "family": "hug", "snippet": " Two men hugging in a green-screen studio. Person 1 (left): a man with a beard, wearing a patterned (leaf/camo print) short-s"}
- {"pair_id": "train_pair10_dance10_cam4_000180_000016", "family": "dance", "snippet": "ung man on the left in a purple T-shirt and gray jeans, and a woman on the right in a black top and khaki pants, in a dance-lik"}
- {"pair_id": "train_pair12_fight12_cam16_000018_000056", "family": "fight", "snippet": "wo people in a green-screen studio. Left person (Person 1): a man with dark hair and a beard, wearing a dark long-sleeve shir"}
- {"pair_id": "train_pair12_fight12_cam16_000025_000061", "family": "fight", "snippet": "on a green screen (chroma key) studio set. Person 1 (left): a man with dark curly hair and a beard, wearing a dark blue long-"}
- {"pair_id": "train_pair12_fight12_cam16_000064_000036", "family": "fight", "snippet": "o of two men on a green-screen studio set. Person 1 (left): a man with dark hair and a beard, wearing a dark long-sleeved shi"}
- {"pair_id": "train_pair12_fight12_cam16_000103_000019", "family": "fight", "snippet": " is the source photo with two people (person 1 on the left: a man with dark curly hair and a beard, wearing a dark long-sleev"}
- {"pair_id": "train_pair12_highfive12_cam4_000140_000124", "family": "highfive", "snippet": " two people standing in a green-screen studio. Left person: a man with black curly hair and a beard, wearing a dark navy long"}
- {"pair_id": "train_pair12_talk12_cam16_000034_000131", "family": "talk", "snippet": " with two people in a green-screen studio. Person 1 (left): a man with black hair and a beard, wearing a dark navy long-sleev"}

### pe_scaffolding

- {"pair_id": "train_pair01_fight01_cam52_000022_000053", "family": "fight", "snippet": "1> and <image4> guides person 2 on the right in <image1>. {\"rewritten_prompt\": \"On <image1>, re-pose the two men to match the target int"}
- {"pair_id": "train_pair01_talk01_cam16_000051_000121", "family": "talk", "snippet": "1> and <image4> guides person 2 on the right in <image1>. {\"rewritten_prompt\": \"On <image1>, re-pose the two men according to the target"}
- {"pair_id": "train_pair12_talk12_cam16_000034_000131", "family": "talk", "snippet": "ntion the target interaction. The instruction says: \"In the rewritten_prompt. Preserve both individuals' facial identities, hairstyles, "}
- {"pair_id": "train_pair14_dance14_cam16_000174_000188", "family": "dance", "snippet": "e3>, <image4>. Wait, the critical instructions say: \"In the rewritten_prompt, describe in 45-80 English words: - the mutual interaction "}

### 动作族词表覆盖（正文是否出现该族动作词）

| family | rated | missing | unrated |
|---|---|---|---|
| argue | 300 | 293 | 0 |
| backhug | 100 | 85 | 0 |
| basketball | 100 | 99 | 0 |
| bend | 300 | 0 | 0 |
| dance | 800 | 717 | 0 |
| fight | 700 | 671 | 0 |
| game | 100 | 98 | 0 |
| highfive | 300 | 153 | 0 |
| hug | 1400 | 387 | 0 |
| jump | 300 | 278 | 0 |
| kiss | 100 | 96 | 0 |
| pose | 100 | 0 | 0 |
| taichi | 100 | 10 | 0 |
| talk | 1800 | 1527 | 0 |
| yoga | 100 | 13 | 0 |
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

- 面板图：`panels/`（145 张，源图带 A/B 圈注 + 目标真值 + `<image3>`/`<image4>`/`<image2>` 骨架）
- 分批阅读材料：`review_batches/batch_*.json`（每批 24 条，按判定分层抽取）
