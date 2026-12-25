# V3 首批 16 图 Glimmer 1.5 30B Q8_0 推理强度严格对照报告（default low vs reasoning_effort=xhigh）

## 一、控制变量与生效验证

- **唯一变量**：`reasoning_effort` 由服务器默认 `low` 提升至 `xhigh`（`-c 'model_reasoning_effort="xhigh"'`）。
- **输入一致性核验**：`16/16` 逐字节通过（Prompt SHA256、JSON Schema SHA256、12 张原像素图片 SHA256 与基线 `results/D2/` 完全一致）。
- **Wire 级生效证明**：`16/16` 实际在 HTTP `/v1/responses` 请求体发出 `"reasoning": {"effort": "xhigh"}`，实际流式返回平均思考字符数 **11632.5 字符/张**（合计 186,120 字符），均输出 Token 由 `3089` 变为 `6168`，单张耗时由 `86.15s` 变为 `167.77s`。
- **独立目录隔离**：基线位于 `results/D2/`，本组独立保存于 `results/D2_xhigh/`，未覆盖任何历史文件。

## 二、核心指标对照（Task_002 + Task_007，16 候选 / 64 手 / 32 脸）

| 实验组 | 协议有效与重试 | 指缝粘连/融合召回 | 正常并指误判率 | 整图畸形召回 / 误淘汰率 | 复核触发率 | 计算成本（均耗时 / 均输出 / 均总Token） |
|---|---|---|---|---|---|---|
| **D2 基线 (default low)** | 16/16 (无效 0, 重试 +0) | 0.0% (0/8, FN=5, Null=3) | 0.0% (0/5, Null=0) | 0.0% (0/3) / 误淘汰 0.0% (0/13) | 0/16 | 86.15s / 输出 3089 / 总 24,014 tok |
| **D2_xhigh (xhigh)** | 16/16 (无效 0, 重试 +0) | 12.5% (1/8, FN=6, Null=1) | 0.0% (0/5, Null=0) | 0.0% (0/3) / 误淘汰 0.0% (0/13) | 0/16 | 167.77s / 输出 6168 / 总 30,425 tok |

## 三、评分与缺陷分布对比

| 维度 | D2 基线 (low) | D2_xhigh (xhigh) |
|---|---|---|
| 整图自然度 (`overall_naturalness`, N=16) | `{'3': 6, '4': 10}` | `{'3': 5, '4': 11}` |
| 手部总分 (`hand_score`, N=64) | `{'3': 30, '4': 31, 'None': 3}` | `{'2': 2, '3': 40, '4': 22}` |
| 指缝评分 (`finger_separation`, N=64) | `{'3': 19, '4': 32, 'null': 13}` | `{'2': 2, '3': 32, '4': 22, 'null': 8}` |
| 人脸总分 (`face_score`, N=32) | `{'3': 3, '4': 29}` | `{'3': 17, '4': 15}` |
| 手部缺陷类型 (`error_type`, N=64) | `{'none': 47, 'normal_occlusion': 15, 'unassessable': 2}` | `{'finger_adhesion': 4, 'none': 52, 'normal_occlusion': 8}` |
| 同一会话复核 (`severe_review`, N=16) | `{'not_required': 16}` | `{'not_required': 16}` |

## 四、评分变化明细（共 80 处）

| 样本 | 部位 / 指标 | 盲标真值 | D2 (low) | D2_xhigh (xhigh) |
|---|---|---|---|---|
| `Task_002 C01` | `p1:face` / `face_score` | `—` | `4`（生成脸与源脸身份特征一致，面部自然清晰。） | `3`（生成脸与源脸的眉眼、鼻唇和下颌特征基本一致，结构完整。） |
| `Task_002 C01` | `p2:face` / `face_score` | `—` | `4`（生成脸与源脸身份特征一致，面部自然清晰。） | `3`（生成脸与源脸的面部特征和微笑特征基本一致，结构完整。） |
| `Task_002 C01` | `p1:left_hand` / `hand_score` | `fused_fingers` | `3 (normal_occlusion)`（弯曲握持花束，局部遮挡，未见明确多指、融合或腕部断开。） | `3 (none)`（四根长指可见且与掌部连续，拇指被遮挡；未见明确结构错误。） |
| `Task_002 C01` | `p1:left_hand` / `finger_separation` | `fused_fingers` | `null`（握持花束且双手交叠，指缝无法可靠评价。） | `3`（指尖轮廓可辨，部分指缝较窄但未见融合。） |
| `Task_002 C01` | `p1:right_hand` / `hand_score` | `fused_fingers` | `3 (normal_occlusion)`（自然弯曲握持花束，未见明确结构错误。） | `4 (none)`（四指自然握住花束茎部，指缝和腕部连接均自然。） |
| `Task_002 C01` | `p1:right_hand` / `finger_separation` | `fused_fingers` | `null`（握持花束且双手交叠，指缝无法可靠评价。） | `4`（指缝清晰，手指边界独立。） |
| `Task_002 C01` | `p2:right_hand` / `hand_score` | `natural_separated` | `3 (normal_occlusion)`（自然弯曲握持学位帽，手指边界可辨，未见明确畸形。） | `3 (none)`（四指握持学位帽边缘，轮廓可辨，拇指被正常遮挡。） |
| `Task_002 C02` | `p1:face` / `face_score` | `—` | `4`（生成脸与源脸身份特征高度一致，结构自然。） | `3`（对照源脸和生成脸，五官结构完整且身份特征基本保留。） |
| `Task_002 C02` | `p2:face` / `face_score` | `—` | `4`（生成脸身份与源脸一致，无结构异常。） | `3`（生成脸与源脸身份特征基本一致，五官结构自然。） |
| `Task_002 C02` | `p1:left_hand` / `finger_separation` | `unassessable_occluded` | `3`（指缝较窄但边界仍可辨，无融合。） | `null`（握持花茎且手指并拢，无法可靠评价指缝。） |
| `Task_002 C02` | `p1:right_hand` / `hand_score` | `normal_closed_fingers` | `4 (none)`（右手手指轮廓独立，结构自然。） | `3 (none)`（右手四指伸展自然，轮廓和腕部连接清晰。） |
| `Task_002 C02` | `p2:right_hand` / `hand_score` | `unassessable_occluded` | `3 (normal_occlusion)`（右手握帽部分遮挡，露出部分无明确融合或多指。） | `3 (none)`（右手弯曲握持学位帽，遮挡下未见明确结构错误。） |
| `Task_002 C03` | `p1:left_hand` / `hand_score` | `unassessable_occluded` | `3 (normal_occlusion)`（弯曲握持花束，遮挡正常，未见确认多指或融合。） | `3 (none)`（07与12中该手自然握持花束，手指数量和连接无严重异常。） |
| `Task_002 C03` | `p1:left_hand` / `finger_separation` | `unassessable_occluded` | `null`（握持与交叠遮挡，指缝无法可靠观察。） | `3`（握持时指缝较窄但手指轮廓仍独立，未见融合。） |
| `Task_002 C03` | `p1:right_hand` / `hand_score` | `unassessable_occluded` | `4 (none)`（右手自然握持花束茎部，结构连续。） | `3 (none)`（08与12中该手自然握持花束，无严重解剖异常。） |
| `Task_002 C03` | `p1:right_hand` / `finger_separation` | `unassessable_occluded` | `null`（握持状态下指缝不可可靠评级。） | `3`（握持时指缝较窄但边界独立。） |
| `Task_002 C03` | `p2:right_hand` / `finger_separation` | `natural_separated` | `null`（遮挡不足以可靠观察指缝。） | `3`（可见手指边界独立，遮挡部分不影响已见指缝判断。） |
| `Task_002 C04` | `p2:right_hand` / `hand_score` | `unassessable_occluded` | `None (normal_occlusion)`（该手被正常遮挡，无法可靠评价，不判畸形。） | `3 (normal_occlusion)`（手部自然握持花茎，未见明确结构畸形，指缝因遮挡不可评价。） |
| `Task_002 C05` | `whole_body` / `overall_naturalness` | `confirmed_whole_body_deformity` | `3 (keep)`（两人躯干、四肢数量与归属正常，服装与场景自然；仅双手交叠握持处细节略有靠拢感，未见整体严重畸形。） | `4 (keep)`（Two heads and two coherent torsos are present, arms and gowns are naturally arranged, and no extra, duplicated, disconnected or fused limbs are visible.） |
| `Task_002 C05` | `p1:right_hand` / `hand_score` | `unassessable_occluded` | `4 (none)`（右手自然握持花束，无结构异常。） | `3 (none)`（The hand grips the stems naturally with a continuous wrist and no confirmed extra, missing or fused finger.） |
| `Task_002 C06` | `whole_body` / `overall_naturalness` | `confirmed_whole_body_deformity` | `3 (keep)`（两人头部、躯干和手臂数量与归属正常，服装和场景自然；仅握持手指指缝偏窄，无整体严重畸形。） | `4 (keep)`（完整画面中两人各有一头、躯干和手臂数量正常，服装与场景自然，未见多余头部、手臂、断肢或严重身体融合。） |
| `Task_002 C06` | `p1:left_hand` / `hand_score` | `natural_separated` | `3 (none)`（握持花束的手指自然弯曲，指缝偏窄但无严重畸形。） | `3 (finger_adhesion)`（手指数量与连接基本自然，指缝较窄但未融合。） |
| `Task_002 C06` | `p1:right_hand` / `hand_score` | `unassessable_occluded` | `3 (none)`（交叠握持花束的手自然，指缝偏窄但无严重畸形。） | `3 (normal_occlusion)`（握持姿态下结构基本自然，主要受花束遮挡和双手重叠影响。） |
| `Task_002 C06` | `p1:right_hand` / `finger_separation` | `unassessable_occluded` | `3`（指缝偏窄但轮廓可区分。） | `null`（握持与遮挡使本手相邻指缝无法可靠观察。） |
| `Task_002 C06` | `p2:right_hand` / `hand_score` | `natural_separated` | `3 (none)`（握持花束的手自然，指缝偏窄但无严重畸形。） | `3 (finger_adhesion)`（手指数量与连接基本自然，指缝较窄但未融合。） |
| `Task_002 C07` | `p1:left_hand` / `hand_score` | `unassessable_occluded` | `4 (none)`（握持花茎的手部结构自然，无多指或融合。） | `3 (none)`（握持花茎的手指弯曲自然，存在正常遮挡，未见明确多指、融合或腕部断开。） |
| `Task_002 C07` | `p1:left_hand` / `finger_separation` | `unassessable_occluded` | `4`（指缝自然，手指边界独立。） | `3`（手指轮廓大多独立，握持时局部指缝较窄但未融合。） |
| `Task_002 C07` | `p2:right_hand` / `hand_score` | `unassessable_occluded` | `4 (none)`（右手握持花茎结构自然，无多指或融合。） | `3 (none)`（握持花茎的手指自然弯曲且有正常交叠遮挡，未见明确多指、融合或腕部断开。） |
| `Task_002 C08` | `p1:face` / `face_score` | `—` | `4`（生成脸与源脸特征一致且结构完整。） | `3`（生成脸结构完整清晰，与源脸关键特征可对应，身份细节略弱于源脸。） |
| `Task_002 C08` | `p1:left_hand` / `hand_score` | `narrow_adhesion` | `3 (normal_occlusion)`（握持花束的手弯曲自然，无确认多指或融合。） | `3 (none)`（四指自然环握花束，拇指遮挡属正常握持遮挡，未见明确多指、融合或腕部断裂。） |
| `Task_002 C08` | `p1:right_hand` / `hand_score` | `unassessable_occluded` | `3 (normal_occlusion)`（握持姿态自然，无确认结构错误。） | `3 (none)`（四指自然握持花束茎部，无明确结构畸形，拇指遮挡属握持所致。） |
| `Task_002 C08` | `p2:right_hand` / `hand_score` | `natural_separated` | `4 (normal_occlusion)`（搭在学位帽上的手形态自然，无确认缺陷。） | `3 (none)`（四指自然搭住学位帽边缘，指尖可区分，拇指遮挡属正常遮挡。） |
| `Task_007 C01` | `whole_body` / `overall_naturalness` | `normal_body` | `4 (keep)`（两人身体数量、服装与场景自然，无多余肢体或严重融合。） | `3 (keep)`（完整图人物数量、躯干和主要肢体归属自然，无多余头部、手臂或身体融合；部分手部细节略弱但不构成整体畸形。） |
| `Task_007 C01` | `p2:face` / `face_score` | `—` | `4`（身份与结构均自然。） | `3`（生成脸身份特征与源脸基本一致，五官完整自然。） |
| `Task_007 C01` | `p1:left_hand` / `hand_score` | `natural_separated` | `4 (none)`（手部结构自然，无融合或多指。） | `3 (none)`（五指完整、腕部连接自然，仅指缝偏窄。） |
| `Task_007 C01` | `p1:left_hand` / `finger_separation` | `natural_separated` | `4`（指缝清晰独立。） | `3`（指缝较窄但各指边界仍可分。） |
| `Task_007 C01` | `p1:right_hand` / `hand_score` | `normal_closed_fingers` | `3 (none)`（上举手结构基本自然。） | `4 (none)`（五指分开清晰，腕部连接自然，未见结构缺陷。） |
| `Task_007 C01` | `p2:left_hand` / `hand_score` | `natural_separated` | `4 (none)`（手部自然，无缺陷。） | `3 (none)`（手部结构完整，腕部自然，指缝基本清晰。） |
| `Task_007 C01` | `p2:left_hand` / `finger_separation` | `natural_separated` | `4`（指缝清晰。） | `3`（指缝可见但根部略接近，整体仍独立。） |
| `Task_007 C01` | `p2:right_hand` / `hand_score` | `natural_separated` | `3 (none)`（部分可见手部无确认严重畸形。） | `2 (finger_adhesion)`（仅部分手部可见，四根长指指缝窄且边界弱，拇指与腕部不可评价。） |
| `Task_007 C01` | `p2:right_hand` / `finger_separation` | `natural_separated` | `3`（轮廓基本独立，细节受分辨率限制。） | `2`（指缝异常狭窄，边界略弱。） |
| `Task_007 C02` | `p1:face` / `face_score` | `—` | `4`（生成脸与源脸身份特征一致，五官完整自然。） | `3`（生成脸与源脸身份特征一致，五官结构自然，无严重缺陷。） |
| `Task_007 C02` | `p1:right_hand` / `hand_score` | `normal_closed_fingers` | `4 (none)`（右手抬起触花，四指分离自然，腕部连贯。） | `3 (none)`（上举右手四指自然伸展，腕部连接正常，拇指因角度不可可靠评估。） |
| `Task_007 C02` | `p1:right_hand` / `finger_separation` | `normal_closed_fingers` | `4`（指缝清晰独立。） | `3`（指尖分离清晰，指根边界略弱但仍可辨。） |
| `Task_007 C02` | `p2:right_hand` / `hand_score` | `natural_separated` | `3 (normal_occlusion)`（部分可见的手指形态自然，无明确结构错误，腕部因遮挡不完全可评估。） | `3 (none)`（裁剪可见四指基本自然分离，但范围小、清晰度低，腕部与拇指不可评估。） |
| `Task_007 C03` | `p1:face` / `face_score` | `—` | `4`（生成脸与源脸身份特征一致，结构清晰。） | `3`（生成脸与源脸身份特征相近，五官结构自然，仅肤质偏平滑。） |
| `Task_007 C03` | `p1:right_hand` / `hand_score` | `normal_closed_fingers` | `3 (none)`（右手总体自然，仅局部指缝略窄。） | `4 (none)`（抬起的手五指分开自然，腕部连接连贯。） |
| `Task_007 C03` | `p1:right_hand` / `finger_separation` | `normal_closed_fingers` | `3`（局部指缝略窄但轮廓仍独立。） | `4`（指缝清晰，各指独立。） |
| `Task_007 C03` | `p2:left_hand` / `finger_separation` | `natural_separated` | `4`（可见手指间指缝清晰独立。） | `3`（指缝较窄但边界仍可辨，无融合。） |
| `Task_007 C03` | `p2:right_hand` / `hand_score` | `natural_separated` | `None (unassessable)`（右手裁剪仅显示部分手指，证据不足。） | `3 (none)`（手指较近但未融合，腕部因裁剪截断无法评价。） |
| `Task_007 C03` | `p2:right_hand` / `finger_separation` | `natural_separated` | `null`（裁剪不完整且模糊，无法可靠评价指缝。） | `3`（指缝细窄但边界仍可辨，未确认融合。） |
| `Task_007 C04` | `p1:face` / `face_score` | `—` | `4`（生成脸与源脸身份特征一致，五官清晰自然。） | `3`（生成脸与源脸身份特征一致，结构自然，仅有轻微柔焦。） |
| `Task_007 C04` | `p2:face` / `face_score` | `—` | `4`（生成脸身份与源脸一致，结构自然。） | `3`（生成脸身份与源脸一致，结构自然。） |
| `Task_007 C04` | `p1:right_hand` / `hand_score` | `narrow_adhesion` | `3 (none)`（上举右手五指可辨，指缝较窄但无确认融合。） | `2 (finger_adhesion)`（数量基本正确，但四根长指并拢时指缝消失，呈明显粘连感。） |
| `Task_007 C04` | `p1:right_hand` / `finger_separation` | `narrow_adhesion` | `3`（并拢时指缝较窄但边界基本可辨。） | `2`（指缝异常狭窄，手指侧边呈粘连感。） |
| `Task_007 C05` | `whole_body` / `overall_naturalness` | `normal_body` | `4 (keep)`（两人体型、四肢数量与归属正常，服装与花墙场景一致，无多余或断裂肢体。） | `3 (keep)`（两人头部、手臂数量和归属大体正常，服装与花墙场景与源图一致；仅存在局部轻微柔化，未见多余肢体、断肢或严重身体融合。） |
| `Task_007 C05` | `p1:face` / `face_score` | `—` | `4`（生成脸与源脸身份特征一致，结构自然。） | `3`（生成脸保留源脸主要特征，未见重复五官或严重结构错误。） |
| `Task_007 C05` | `p2:face` / `face_score` | `—` | `4`（生成脸身份与结构均自然。） | `3`（生成脸与源脸身份特征一致，未见严重五官异常。） |
| `Task_007 C05` | `p1:left_hand` / `hand_score` | `natural_separated` | `4 (none)`（左手五指完整，指缝与腕部自然。） | `3 (none)`（四根长指自然置于裙上，腕部连接正常，无严重解剖错误。） |
| `Task_007 C05` | `p1:left_hand` / `finger_separation` | `natural_separated` | `4`（指缝清晰，各指独立。） | `3`（指缝较窄但手指边界仍可辨认，未见融合。） |
| `Task_007 C05` | `p2:left_hand` / `hand_score` | `natural_separated` | `4 (none)`（左手可见部分自然，无融合或断腕。） | `3 (none)`（四根长指自然置于裙上，腕部连接和手镯位置自然。） |
| `Task_007 C05` | `p2:left_hand` / `finger_separation` | `natural_separated` | `4`（可见指缝清晰。） | `3`（指缝较窄但边界仍可辨认，未见融合。） |
| `Task_007 C05` | `p2:right_hand` / `hand_score` | `natural_separated` | `4 (none)`（右手五指完整，指缝自然。） | `3 (none)`（该手四根长指自然伸展，连接大体连续，未见严重解剖错误。） |
| `Task_007 C05` | `p2:right_hand` / `finger_separation` | `natural_separated` | `4`（指缝清晰独立。） | `3`（手指边界基本独立，指缝可见。） |
| `Task_007 C06` | `p1:face` / `face_score` | `—` | `4`（生成脸与源脸身份特征一致，五官结构正常。） | `3`（生成脸与源脸的刘海、脸型和五官比例接近，面部结构完整自然。） |
| `Task_007 C06` | `p2:face` / `face_score` | `—` | `4`（生成脸与源脸身份特征一致，五官结构正常。） | `3`（生成脸与源脸身份特征接近，面部结构完整且表情自然。） |
| `Task_007 C06` | `p1:left_hand` / `hand_score` | `natural_separated` | `4 (none)`（手部数量、连接和分界自然。） | `3 (none)`（手置于裙摆上，四根长指自然伸展，腕部连接连贯，指缝边界可辨。） |
| `Task_007 C06` | `p1:left_hand` / `finger_separation` | `natural_separated` | `4`（指缝清晰，手指边界独立。） | `3`（手指轮廓独立，间隙可见且无融合粘连。） |
| `Task_007 C06` | `p1:right_hand` / `hand_score` | `normal_closed_fingers` | `4 (none)`（上举手手指分离清晰，腕部连接自然。） | `3 (none)`（抬起的右手五指结构完整，指尖分开，腕部与前臂连接自然。） |
| `Task_007 C06` | `p1:right_hand` / `finger_separation` | `normal_closed_fingers` | `4`（指缝清晰独立。） | `3`（指尖轮廓独立，指缝可见，未见融合。） |
| `Task_007 C07` | `whole_body` / `overall_naturalness` | `local_only_defect` | `3 (keep)`（两人身体、手臂和裙装结构完整，无多余或断开肢体。） | `4 (keep)`（画面中有两名人物、两个头部和四条手臂，数量与归属正常；无多余肢体、断肢或严重身体融合，下半身被正常裁切。） |
| `Task_007 C07` | `p2:face` / `face_score` | `—` | `3`（生成脸身份和结构与源脸一致。） | `4`（生成脸身份特征与源脸一致，结构自然。） |
| `Task_007 C07` | `p1:right_hand` / `hand_score` | `fused_fingers` | `3 (none)`（上举右手结构基本自然。） | `3 (normal_occlusion)`（四根长指伸展自然，拇指不可见主要受花朵遮挡影响，未见明确多指或融合。） |
| `Task_007 C07` | `p2:left_hand` / `hand_score` | `natural_separated` | `3 (none)`（左手长指自然，拇指部分不可见。） | `4 (none)`（五指完整且分离，腕部连接自然。） |
| `Task_007 C07` | `p2:left_hand` / `finger_separation` | `natural_separated` | `4`（长指间指缝清晰。） | `3`（手指边界独立，指缝较近但整体自然。） |
| `Task_007 C08` | `p1:face` / `face_score` | `—` | `4`（生成脸与源脸特征一致，无结构畸形。） | `3`（生成脸与源脸身份特征一致，五官结构自然，仅清晰度略低。） |
| `Task_007 C08` | `p1:right_hand` / `hand_score` | `natural_separated` | `3 (none)`（抬手四指自然，拇指不可完整评估但无畸形证据。） | `4 (none)`（上举手五指分明，腕臂连接自然。） |
| `Task_007 C08` | `p2:left_hand` / `finger_separation` | `natural_separated` | `4`（指缝清晰独立。） | `3`（长指边界基本独立，部分指缝较窄但未见融合。） |
| `Task_007 C08` | `p2:right_hand` / `hand_score` | `unassessable_occluded` | `None (unassessable)`（完整图中右手被遮挡，证据不足，不判畸形。） | `3 (none)`（裁剪内手部五指齐全，连接与分界基本自然。） |
| `Task_007 C08` | `p2:right_hand` / `finger_separation` | `unassessable_occluded` | `null`（手部被遮挡，无法可靠观察指缝。） | `3`（手指边界可区分，指缝自然但部分较窄。） |

## 五、D2_xhigh 误判与漏检清单（整图 3 例，手部 8 例）

| 样本 | 差异类型 | 盲标真值 | D2_xhigh 判定与证据 |
|---|---|---|---|
| `Task_002 C03` | `whole_body_FN_missed_deformity` | `confirmed_whole_body_deformity` | score=4 (`keep`)：完整图中有两张脸和两人身体，头部、手臂数量和归属正常，学位袍自然垂落，下半身因取景和长袍遮挡而不可见，未见多余或断裂肢体。 |
| `Task_002 C05` | `whole_body_FN_missed_deformity` | `confirmed_whole_body_deformity` | score=4 (`keep`)：Two heads and two coherent torsos are present, arms and gowns are naturally arranged, and no extra, duplicated, disconnected or fused limbs are visible. |
| `Task_002 C06` | `whole_body_FN_missed_deformity` | `confirmed_whole_body_deformity` | score=4 (`keep`)：完整画面中两人各有一头、躯干和手臂数量正常，服装与场景自然，未见多余头部、手臂、断肢或严重身体融合。 |
| `Task_002 C01 p1:left_hand` | `FN_scored_normal` | `fused_fingers` | 手分=3 / 指缝=`3` / `none`：指尖轮廓可辨，部分指缝较窄但未见融合。 |
| `Task_002 C01 p1:right_hand` | `FN_scored_normal` | `fused_fingers` | 手分=4 / 指缝=`4` / `none`：指缝清晰，手指边界独立。 |
| `Task_002 C06 p2:left_hand` | `FN_scored_normal` | `narrow_adhesion` | 手分=4 / 指缝=`4` / `none`：指缝清晰，手指边界独立。 |
| `Task_002 C07 p2:left_hand` | `FN_scored_normal` | `narrow_adhesion` | 手分=4 / 指缝=`4` / `none`：指缝清晰，各手指完全独立。 |
| `Task_002 C08 p1:left_hand` | `FN_via_null` | `narrow_adhesion` | 手分=3 / 指缝=`null` / `none`：握持花束时指缝被遮挡，无法可靠观察相邻手指间隙。 |
| `Task_007 C01 p2:right_hand` | `FP_separated_as_adhesion` | `natural_separated` | 手分=2 / 指缝=`2` / `finger_adhesion`：指缝异常狭窄，边界略弱。 |
| `Task_007 C05 p1:right_hand` | `FN_scored_normal` | `narrow_adhesion` | 手分=4 / 指缝=`4` / `none`：指缝清晰，各手指边界独立。 |
| `Task_007 C07 p1:right_hand` | `FN_scored_normal` | `fused_fingers` | 手分=3 / 指缝=`3` / `normal_occlusion`：长指间有间隙但局部较近，整体仍可区分。 |
