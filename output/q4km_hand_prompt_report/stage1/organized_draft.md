# 双人手势编辑：q4km 手部描述驱动的 Qwen 提示词工程汇报

本汇报汇总 6 个样本（含握手样本 t04），逐一呈现两条链路的完整提示词与对应生成图：

- **q4km 提示词**：给视觉语言模型（Qwen3.5-9B PE-I2I，Q4_K_M 量化）的指令，只喂目标姿态参考图（B 图），让它用纯空间指代描述手部动作与接触/遮挡关系，禁止性别、年龄、身份词。
- **qwen 提示词**：给生成模型（原生 Qwen-Image-2.1 Base，4 图参考、无 Adapter/LoRA）的完整提示词，模板中的 `{hand_interaction_description}` 占位符由 q4km 的描述填充。
- 每个样本附**目标姿态参考图**与**生成结果图**，便于核对描述与出图的一致性。

> 公共生成参数：seed=42、30 steps、resolution=768、true_cfg_scale=1.0；4 图参考槽位为 `[源图 A, 联合骨架 T, A 人脸 SR, B 人脸 SR]`。模板与 q4km 指令对所有样本完全一致，仅手部描述段逐样本变化。

## 一、通用提示词模板（所有样本共用）

### 1.1 q4km 提示词（手部描述指令）

```text
Carefully examine the hands of both people in the input image. Describe only their hand poses, hand interaction details, and the local spatial and occlusion relationships around the hands. Refer to each person strictly by spatial position — "the person on the left" / "the person on the right" — never by gender, age, identity, or appearance, and never infer or state anyone's sex or age. Do not use any gendered pronouns or nouns (he, she, his, her, him, man, woman, male, female, older, younger, gentleman, lady); say "the person on the left/right", "their", "they", or "the other person" instead.
Focus on:
- Which person's hand (the left person's or the right person's) is visible or involved in the interaction.
- Specific hand actions, such as shaking hands, holding hands, gripping, supporting, embracing, touching, making a gesture, or resting naturally.
- Exact contact locations and contact patterns between hands and nearby regions such as the other hand, face, hair, shoulder, arm, torso, or objects.
- Palm orientation, finger articulation, finger curvature, thumb placement, gripping patterns, and finger arrangement.
- Wrist orientation, the relative positions of the hands, which hand is in front or behind, which parts are occluded, and which fingers are fully visible or only partially visible.
- How to reproduce the hand pose and interaction naturally, with anatomically correct hand structures, physically plausible contact, and coherent depth ordering.
Prioritize detailed descriptions of the interacting or visually important hands, followed by the configurations of other visible hands. Do not invent details for fingers or contact patterns that are occluded or cannot be reliably determined; describe only what can be confidently observed.
Focus exclusively on the hands and their local contact, spatial, and occlusion relationships. Do not describe full-body poses, physical appearance, facial details, clothing, backgrounds, scenes, or unrelated content.
Use direct, imperative language suitable for an image generation prompt. Output a single precise, specific, and concise English paragraph of 60–120 words, without headings, lists, explanations, or analysis.
```

### 1.2 qwen 提示词模板（含占位符）

```text
Edit the two existing people in <image1> to match the target interaction pose. <image1> provides their identities, body proportions, hairstyles, clothing, accessories, and scene appearance. <image2> provides the target combined dual-person skeleton. <image3> and <image4> provide high-resolution facial references for Person 1 and Person 2, respectively, used exclusively to preserve facial identity and fine details, not as pose or spatial layout references. Preserve the original identities, appearance, and scene while generating a natural and realistic interaction.
Strictly follow <image2> as the primary geometric control for both people, including their body positions, orientations, joint locations, limb configurations, relative distances, and interaction positions. Accurately reproduce the spatial layout and pose structure defined by the skeleton. Allow facial expressions, clothing folds, occlusions, and lighting to adapt naturally to the target pose.
{hand_interaction_description}
Avoid identity swapping, duplicated or missing people, facial distortion, deformed limbs, extra or missing fingers, fused hands, disconnected joints, unnatural body intersections, and incorrect occlusions. Do not directly paste the facial references into the generated image. The skeleton is an invisible geometric control signal and must never appear as visible bones, lines, keypoints, wireframes, or pose markers. Generate a photorealistic, anatomically coherent, and identity-consistent photograph.
```

## 二、样本 t04：握手（正式握手 · Q4_K_M 带指代描述版）

**q4km 生成的手部描述**（填入 qwen 模板占位符的原文）：

```text
Render a firm natural handshake at the center between the two men: the older man's right hand wraps over the younger man's right hand with palm angled downward, fingers curled around the back of the younger hand and thumb resting along the knuckles, while the younger man's right hand grips back with fingers extending through the older man's hold, wrists meeting at a slight angle with correct finger counts and plausible contact pressure. The older man's left hand hangs relaxed at his side, fingers loosely curved and partially hidden by his jacket near the thigh. The younger man's left hand stays tucked in his trouser pocket, showing only the wrist and thumb base at the pocket opening. Keep every hand anatomically coherent with natural joint articulation.
```

**填入描述后的完整 qwen 提示词**：

```text
Edit the two existing people in <image1> to match the target interaction pose. <image1> provides their identities, body proportions, hairstyles, clothing, accessories, and scene appearance. <image2> provides the target combined dual-person skeleton. <image3> and <image4> provide high-resolution facial references for Person 1 and Person 2, respectively, used exclusively to preserve facial identity and fine details, not as pose or spatial layout references. Preserve the original identities, appearance, and scene while generating a natural and realistic interaction.
Strictly follow <image2> as the primary geometric control for both people, including their body positions, orientations, joint locations, limb configurations, relative distances, and interaction positions. Accurately reproduce the spatial layout and pose structure defined by the skeleton. Allow facial expressions, clothing folds, occlusions, and lighting to adapt naturally to the target pose.
Render a firm natural handshake at the center between the two men: the older man's right hand wraps over the younger man's right hand with palm angled downward, fingers curled around the back of the younger hand and thumb resting along the knuckles, while the younger man's right hand grips back with fingers extending through the older man's hold, wrists meeting at a slight angle with correct finger counts and plausible contact pressure. The older man's left hand hangs relaxed at his side, fingers loosely curved and partially hidden by his jacket near the thigh. The younger man's left hand stays tucked in his trouser pocket, showing only the wrist and thumb base at the pocket opening. Keep every hand anatomically coherent with natural joint articulation.
Avoid identity swapping, duplicated or missing people, facial distortion, deformed limbs, extra or missing fingers, fused hands, disconnected joints, unnatural body intersections, and incorrect occlusions. Do not directly paste the facial references into the generated image. The skeleton is an invisible geometric control signal and must never appear as visible bones, lines, keypoints, wireframes, or pose markers. Generate a photorealistic, anatomically coherent, and identity-consistent photograph.
```

**目标姿态参考图**：

![t04 目标姿态参考](D:/codeplus/pictureedit/output/q4km_hand_prompt_report/sources/images/t04/ref.png)

**生成结果图**：

![t04 生成结果](D:/codeplus/pictureedit/output/q4km_hand_prompt_report/sources/images/t04/gen.png)

## 三、样本 t05：两人并排站立，双手自然下垂

**q4km 生成的手部描述**（填入 qwen 模板占位符的原文）：

```text
Render both hands with natural anatomy and correct contact. The person on the right wraps the right arm around the back of the person on the left and rests the right hand on the left person's far shoulder, palm against the upper arm, four fingers relaxed and curved over the shoulder, thumb tucked toward the front edge of the torso, the hand placed in front of the shoulder occluding the skin beneath, wrist angled to continue seamlessly into the right person's back. The person on the left hangs the right arm at the side with the right hand in front of the side of the skirt, fingers loosely extended, thumb turned toward the inner arm. The left arms of both people stay hidden behind the bodies so no additional hands appear. Preserve correct finger counts, plausible contact, depth ordering, and occlusion of the visible hands only.
```

**填入描述后的完整 qwen 提示词**：

```text
Edit the two existing people in <image1> to match the target interaction pose. <image1> provides their identities, body proportions, hairstyles, clothing, accessories, and scene appearance. <image2> provides the target combined dual-person skeleton. <image3> and <image4> provide high-resolution facial references for Person 1 and Person 2, respectively, used exclusively to preserve facial identity and fine details, not as pose or spatial layout references. Preserve the original identities, appearance, and scene while generating a natural and realistic interaction.
Strictly follow <image2> as the primary geometric control for both people, including their body positions, orientations, joint locations, limb configurations, relative distances, and interaction positions. Accurately reproduce the spatial layout and pose structure defined by the skeleton. Allow facial expressions, clothing folds, occlusions, and lighting to adapt naturally to the target pose.
Render both hands with natural anatomy and correct contact. The person on the right wraps the right arm around the back of the person on the left and rests the right hand on the left person's far shoulder, palm against the upper arm, four fingers relaxed and curved over the shoulder, thumb tucked toward the front edge of the torso, the hand placed in front of the shoulder occluding the skin beneath, wrist angled to continue seamlessly into the right person's back. The person on the left hangs the right arm at the side with the right hand in front of the side of the skirt, fingers loosely extended, thumb turned toward the inner arm. The left arms of both people stay hidden behind the bodies so no additional hands appear. Preserve correct finger counts, plausible contact, depth ordering, and occlusion of the visible hands only.
Avoid identity swapping, duplicated or missing people, facial distortion, deformed limbs, extra or missing fingers, fused hands, disconnected joints, unnatural body intersections, and incorrect occlusions. Do not directly paste the facial references into the generated image. The skeleton is an invisible geometric control signal and must never appear as visible bones, lines, keypoints, wireframes, or pose markers. Generate a photorealistic, anatomically coherent, and identity-consistent photograph.
```

**目标姿态参考图**：

![t05 目标姿态参考](D:/codeplus/pictureedit/output/q4km_hand_prompt_report/sources/images/t05/ref.png)

**生成结果图**：

![t05 生成结果](D:/codeplus/pictureedit/output/q4km_hand_prompt_report/sources/images/t05/gen.png)

## 四、样本 t06：抱臂 + 单臂后绕搭肩

**q4km 生成的手部描述**（填入 qwen 模板占位符的原文）：

```text
The person on the left is with arms crossed in front of the chest: the right hand, wearing a thin dark bracelet, rests on the left upper arm with curled relaxed fingers and the thumb tucked along the arm, and the left hand shows only partially visible curled fingers at the opposite end of the crossed forearms. The person on the right wraps the left arm behind the back of the person on the left, with the forearm running along the left edge of the frame and the hand fully occluded behind the person on the left's shoulder, while the raised right arm passes in front of the background with the hand extending beyond the frame. Keep every visible hand anatomically correct with natural finger articulation, plausible wrist orientation, and coherent depth ordering. Render the person on the left's crossed forearms in front of their own torso, with the person on the right's raised arm clearly layered above the background in depth.
```

**填入描述后的完整 qwen 提示词**：

```text
Edit the two existing people in <image1> to match the target interaction pose. <image1> provides their identities, body proportions, hairstyles, clothing, accessories, and scene appearance. <image2> provides the target combined dual-person skeleton. <image3> and <image4> provide high-resolution facial references for Person 1 and Person 2, respectively, used exclusively to preserve facial identity and fine details, not as pose or spatial layout references. Preserve the original identities, appearance, and scene while generating a natural and realistic interaction.
Strictly follow <image2> as the primary geometric control for both people, including their body positions, orientations, joint locations, limb configurations, relative distances, and interaction positions. Accurately reproduce the spatial layout and pose structure defined by the skeleton. Allow facial expressions, clothing folds, occlusions, and lighting to adapt naturally to the target pose.
The person on the left is with arms crossed in front of the chest: the right hand, wearing a thin dark bracelet, rests on the left upper arm with curled relaxed fingers and the thumb tucked along the arm, and the left hand shows only partially visible curled fingers at the opposite end of the crossed forearms. The person on the right wraps the left arm behind the back of the person on the left, with the forearm running along the left edge of the frame and the hand fully occluded behind the person on the left's shoulder, while the raised right arm passes in front of the background with the hand extending beyond the frame. Keep every visible hand anatomically correct with natural finger articulation, plausible wrist orientation, and coherent depth ordering. Render the person on the left's crossed forearms in front of their own torso, with the person on the right's raised arm clearly layered above the background in depth.
Avoid identity swapping, duplicated or missing people, facial distortion, deformed limbs, extra or missing fingers, fused hands, disconnected joints, unnatural body intersections, and incorrect occlusions. Do not directly paste the facial references into the generated image. The skeleton is an invisible geometric control signal and must never appear as visible bones, lines, keypoints, wireframes, or pose markers. Generate a photorealistic, anatomically coherent, and identity-consistent photograph.
```

**目标姿态参考图**：

![t06 目标姿态参考](D:/codeplus/pictureedit/output/q4km_hand_prompt_report/sources/images/t06/ref.png)

**生成结果图**：

![t06 生成结果](D:/codeplus/pictureedit/output/q4km_hand_prompt_report/sources/images/t06/gen.png)

## 五、样本 t07：双手框脸 + 双手比 V

**q4km 生成的手部描述**（填入 qwen 模板占位符的原文）：

```text
"the person on the left raises both hands to frame the face, palms turned inward, four fingers of each hand spread and curved along the cheeks, thumbs tucked toward the jaw, wrists tilted upward, hands partially overlapping the chin. The person on the right makes a two-finger V sign with their right hand raised at the upper left beside the left person's head, index and middle fingers extended, thumb pressing the remaining fingers, the hand partially occluded by the left person's hair, and raises the left hand at the upper right of the frame in the same two-finger V sign, fully visible. Reproduce every hand with correct finger count, joint curvature, contact against the face and head, and coherent depth ordering between hands, hair, and bodies."
```

**填入描述后的完整 qwen 提示词**：

```text
Edit the two existing people in <image1> to match the target interaction pose. <image1> provides their identities, body proportions, hairstyles, clothing, accessories, and scene appearance. <image2> provides the target combined dual-person skeleton. <image3> and <image4> provide high-resolution facial references for Person 1 and Person 2, respectively, used exclusively to preserve facial identity and fine details, not as pose or spatial layout references. Preserve the original identities, appearance, and scene while generating a natural and realistic interaction.
Strictly follow <image2> as the primary geometric control for both people, including their body positions, orientations, joint locations, limb configurations, relative distances, and interaction positions. Accurately reproduce the spatial layout and pose structure defined by the skeleton. Allow facial expressions, clothing folds, occlusions, and lighting to adapt naturally to the target pose.
"the person on the left raises both hands to frame the face, palms turned inward, four fingers of each hand spread and curved along the cheeks, thumbs tucked toward the jaw, wrists tilted upward, hands partially overlapping the chin. The person on the right makes a two-finger V sign with their right hand raised at the upper left beside the left person's head, index and middle fingers extended, thumb pressing the remaining fingers, the hand partially occluded by the left person's hair, and raises the left hand at the upper right of the frame in the same two-finger V sign, fully visible. Reproduce every hand with correct finger count, joint curvature, contact against the face and head, and coherent depth ordering between hands, hair, and bodies."
Avoid identity swapping, duplicated or missing people, facial distortion, deformed limbs, extra or missing fingers, fused hands, disconnected joints, unnatural body intersections, and incorrect occlusions. Do not directly paste the facial references into the generated image. The skeleton is an invisible geometric control signal and must never appear as visible bones, lines, keypoints, wireframes, or pose markers. Generate a photorealistic, anatomically coherent, and identity-consistent photograph.
```

**目标姿态参考图**：

![t07 目标姿态参考](D:/codeplus/pictureedit/output/q4km_hand_prompt_report/sources/images/t07/ref.png)

**生成结果图**：

![t07 生成结果](D:/codeplus/pictureedit/output/q4km_hand_prompt_report/sources/images/t07/gen.png)

## 六、样本 t08：半心形 + 比 V

**q4km 生成的手部描述**（填入 qwen 模板占位符的原文）：

```text
Keep the exact hand poses, gestures, and local occlusion relationships of both people. The person on the left has two raised hands: the right hand lifted beside the head with fingers extended upward and spread in an open gesture, and the left hand curved in front of the cheek with fingertips touching the side of the face in a half-heart shape. The person on the right has one visible raised hand making a V-sign with the index and middle fingers extended and spread, the thumb resting over the folded ring and little fingers, raised in front of the upper body. The right hand of the person on the right stays hidden at the side as in the input; maintain anatomically correct finger counts, coherent depth ordering, and the same contact points against adjacent body regions.
```

**填入描述后的完整 qwen 提示词**：

```text
Edit the two existing people in <image1> to match the target interaction pose. <image1> provides their identities, body proportions, hairstyles, clothing, accessories, and scene appearance. <image2> provides the target combined dual-person skeleton. <image3> and <image4> provide high-resolution facial references for Person 1 and Person 2, respectively, used exclusively to preserve facial identity and fine details, not as pose or spatial layout references. Preserve the original identities, appearance, and scene while generating a natural and realistic interaction.
Strictly follow <image2> as the primary geometric control for both people, including their body positions, orientations, joint locations, limb configurations, relative distances, and interaction positions. Accurately reproduce the spatial layout and pose structure defined by the skeleton. Allow facial expressions, clothing folds, occlusions, and lighting to adapt naturally to the target pose.
Keep the exact hand poses, gestures, and local occlusion relationships of both people. The person on the left has two raised hands: the right hand lifted beside the head with fingers extended upward and spread in an open gesture, and the left hand curved in front of the cheek with fingertips touching the side of the face in a half-heart shape. The person on the right has one visible raised hand making a V-sign with the index and middle fingers extended and spread, the thumb resting over the folded ring and little fingers, raised in front of the upper body. The right hand of the person on the right stays hidden at the side as in the input; maintain anatomically correct finger counts, coherent depth ordering, and the same contact points against adjacent body regions.
Avoid identity swapping, duplicated or missing people, facial distortion, deformed limbs, extra or missing fingers, fused hands, disconnected joints, unnatural body intersections, and incorrect occlusions. Do not directly paste the facial references into the generated image. The skeleton is an invisible geometric control signal and must never appear as visible bones, lines, keypoints, wireframes, or pose markers. Generate a photorealistic, anatomically coherent, and identity-consistent photograph.
```

**目标姿态参考图**：

![t08 目标姿态参考](D:/codeplus/pictureedit/output/q4km_hand_prompt_report/sources/images/t08/ref.png)

**生成结果图**：

![t08 生成结果](D:/codeplus/pictureedit/output/q4km_hand_prompt_report/sources/images/t08/gen.png)

## 七、样本 t13：比心手势

**q4km 生成的手部描述**（填入 qwen 模板占位符的原文）：

```text
Keep all non-hand elements of the image unchanged. The person on the left rests their right hand on their hip at waist height, fingers extended forward along the waistband with the thumb tucked behind and coherent knuckle bends, while their left arm stays hidden behind the other person. The person on the right grips a small white handheld fan with their right hand at chest height, fingers wrapped around the fan body with the thumb bracing its side, and raises their left hand beside their head in a V sign with index and middle fingers extended and the remaining fingers curled into the palm. The hip-resting hand sits in front of the waistband, the fan-holding hand overlaps the front of the torso, and the raised V-sign hand floats in front of the metal railing, with correct finger counts, natural wrist alignment and consistent depth ordering throughout.
```

**填入描述后的完整 qwen 提示词**：

```text
Edit the two existing people in <image1> to match the target interaction pose. <image1> provides their identities, body proportions, hairstyles, clothing, accessories, and scene appearance. <image2> provides the target combined dual-person skeleton. <image3> and <image4> provide high-resolution facial references for Person 1 and Person 2, respectively, used exclusively to preserve facial identity and fine details, not as pose or spatial layout references. Preserve the original identities, appearance, and scene while generating a natural and realistic interaction.
Strictly follow <image2> as the primary geometric control for both people, including their body positions, orientations, joint locations, limb configurations, relative distances, and interaction positions. Accurately reproduce the spatial layout and pose structure defined by the skeleton. Allow facial expressions, clothing folds, occlusions, and lighting to adapt naturally to the target pose.
Keep all non-hand elements of the image unchanged. The person on the left rests their right hand on their hip at waist height, fingers extended forward along the waistband with the thumb tucked behind and coherent knuckle bends, while their left arm stays hidden behind the other person. The person on the right grips a small white handheld fan with their right hand at chest height, fingers wrapped around the fan body with the thumb bracing its side, and raises their left hand beside their head in a V sign with index and middle fingers extended and the remaining fingers curled into the palm. The hip-resting hand sits in front of the waistband, the fan-holding hand overlaps the front of the torso, and the raised V-sign hand floats in front of the metal railing, with correct finger counts, natural wrist alignment and consistent depth ordering throughout.
Avoid identity swapping, duplicated or missing people, facial distortion, deformed limbs, extra or missing fingers, fused hands, disconnected joints, unnatural body intersections, and incorrect occlusions. Do not directly paste the facial references into the generated image. The skeleton is an invisible geometric control signal and must never appear as visible bones, lines, keypoints, wireframes, or pose markers. Generate a photorealistic, anatomically coherent, and identity-consistent photograph.
```

**目标姿态参考图**：

![t13 目标姿态参考](D:/codeplus/pictureedit/output/q4km_hand_prompt_report/sources/images/t13/ref.png)

**生成结果图**：

![t13 生成结果](D:/codeplus/pictureedit/output/q4km_hand_prompt_report/sources/images/t13/gen.png)
