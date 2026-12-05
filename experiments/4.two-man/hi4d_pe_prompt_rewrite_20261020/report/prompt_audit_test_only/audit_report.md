# Hi4D 全量提示词逐条审查 (2026-10-27)

- 审查条目: 600（`prompts/` 下 v1/v2/test.jsonl 三份 md5 相同，实际审查的是训练消费的 `compiled_prompt_inference`）
- 与配对清单 join 失败: 0

## 左右归属判定（几何真值 = 跟踪身份 A/B 的骨架 npy、人体掩码、骨架 PNG 三种量法）

| verdict | 数量 | 占比 |
|---|---|---|
| ambiguous | 286 | 47.7% |
| swapped_by_text | 161 | 26.8% |
| self_corrected | 100 | 16.7% |
| swapped_by_text_reverse | 35 | 5.8% |
| ok_binding | 18 | 3.0% |

### 按 split

- test: ambiguous=286, ok_binding=18, self_corrected=100, swapped_by_text=161, swapped_by_text_reverse=35

### 按动作族

| family | n | ambiguous | ok_binding | self_corrected | swapped_by_text | swapped_by_text_reverse |
|---|---|---|---|---|---|---|
| backhug | 100 | 49 | 0 | 16 | 35 | 0 |
| dance | 100 | 47 | 18 | 0 | 0 | 35 |
| hug | 100 | 41 | 0 | 33 | 26 | 0 |
| pose | 100 | 57 | 0 | 13 | 30 | 0 |
| taichi | 100 | 48 | 0 | 25 | 27 | 0 |
| yoga | 100 | 44 | 0 | 13 | 43 | 0 |

## 文本契约缺陷

### target_photograph  (3 例展示)

- `test_pair00_taichi00_cam4_000069_000016` {"family": "taichi", "snippet": "<image3>, <image4> using the target interaction as the target reference pose. Person 1 (left skeleton in <image3>) stands faci"}
- `test_pair02_dance02_cam4_000104_000145` {"family": "dance", "snippet": "mage4>, transferring only the pose kinematics from the target reference photograph conceptually represented by those skeletons"}
- `test_pair02_pose02_cam52_000057_000110` {"family": "pose", "snippet": "and render the result as a new photograph matching the target reference pose layout. Person 1 (left skeleton <image3>) stands "}

### guide_color  (12 例展示)

- `test_pair00_hug00_cam4_000026_000072` {"family": "hug", "snippet": "appearance from the pose guides, and do not render any skeleton lines or guide colors."}
- `test_pair00_hug00_cam4_000026_000075` {"family": "hug", "snippet": "appearance from the pose guides, and do not render any skeleton lines or guide colors."}
- `test_pair00_hug00_cam4_000026_000076` {"family": "hug", "snippet": "appearance from the pose guides, and do not render any skeleton lines or guide colors."}
- `test_pair00_hug00_cam4_000026_000079` {"family": "hug", "snippet": "appearance from the pose guides, and do not render any skeleton lines or guide colors."}
- `test_pair00_hug00_cam4_000026_000081` {"family": "hug", "snippet": "appearance from the pose guides, and do not render any skeleton lines or guide colors."}
- `test_pair00_hug00_cam4_000026_000084` {"family": "hug", "snippet": "appearance from the pose guides, and do not render any skeleton lines or guide colors."}
- `test_pair00_hug00_cam4_000026_000087` {"family": "hug", "snippet": "appearance from the pose guides, and do not render any skeleton lines or guide colors."}
- `test_pair00_hug00_cam4_000026_000089` {"family": "hug", "snippet": "appearance from the pose guides, and do not render any skeleton lines or guide colors."}
- `test_pair00_hug00_cam4_000026_000092` {"family": "hug", "snippet": "appearance from the pose guides, and do not render any skeleton lines or guide colors."}
- `test_pair00_hug00_cam4_000026_000095` {"family": "hug", "snippet": "appearance from the pose guides, and do not render any skeleton lines or guide colors."}
- `test_pair00_hug00_cam4_000026_000097` {"family": "hug", "snippet": "appearance from the pose guides, and do not render any skeleton lines or guide colors."}
- `test_pair00_hug00_cam4_000026_000100` {"family": "hug", "snippet": "appearance from the pose guides, and do not render any skeleton lines or guide colors."}

### third_person  (0 例展示)


### action_not_described  (12 例展示)

- `test_pair00_hug00_cam4_000026_000075` {"family": "hug", "action": "hug00", "is_contact": false}
- `test_pair00_hug00_cam4_000026_000076` {"family": "hug", "action": "hug00", "is_contact": false}
- `test_pair00_hug00_cam4_000026_000081` {"family": "hug", "action": "hug00", "is_contact": false}
- `test_pair00_hug00_cam4_000067_000075` {"family": "hug", "action": "hug00", "is_contact": false}
- `test_pair00_hug00_cam4_000067_000076` {"family": "hug", "action": "hug00", "is_contact": false}
- `test_pair00_hug00_cam4_000067_000079` {"family": "hug", "action": "hug00", "is_contact": false}
- `test_pair00_hug00_cam4_000067_000114` {"family": "hug", "action": "hug00", "is_contact": true}
- `test_pair00_hug00_cam4_000067_000120` {"family": "hug", "action": "hug00", "is_contact": true}
- `test_pair00_hug00_cam4_000109_000034` {"family": "hug", "action": "hug00", "is_contact": false}
- `test_pair00_hug00_cam4_000109_000042` {"family": "hug", "action": "hug00", "is_contact": false}
- `test_pair00_hug00_cam4_000109_000043` {"family": "hug", "action": "hug00", "is_contact": false}
- `test_pair00_hug00_cam4_000109_000046` {"family": "hug", "action": "hug00", "is_contact": false}

### word_count  (4 例展示)

- `test_pair00_taichi00_cam4_000069_000046` {"words": 127}
- `test_pair00_yoga00_cam4_000001_000126` {"words": 141}
- `test_pair00_yoga00_cam4_000140_000052` {"words": 132}
- `test_pair02_dance02_cam4_000011_000085` {"words": 131}
