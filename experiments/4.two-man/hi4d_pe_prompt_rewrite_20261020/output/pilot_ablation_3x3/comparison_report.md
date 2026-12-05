# Hi4D 双人姿态提示词消融实验报告（3x3 对比）

**评测时间**: 2026-10-21 11:28:34

**实验设计**:

- **Condition 1 (3 图基线)**: A + 双人合并骨架 + B
- **Condition 2 (5 图融合)**: A + 双人合并骨架 + 人物1独立骨架 + 人物2独立骨架 + B
- **Condition 3 (4 图解耦)**: A + 人物1独立骨架 + 人物2独立骨架 + B

---

## 样本 1: Sample 1 (hug00 - front hug)

- **Pair ID**: `test_pair00_hug00_cam4_000109_000026`
- **动作类型**: `hug00`

| 实验组别 | 输入图数 | 生成词数 | 耗时(s) | 目标图泄露违规 |
| :--- | :--- | :--- | :--- | :--- |
| **Condition 1 (3-Img Baseline: A + Combined Skeleton + B)** | 3 张 | 268 词 | 19.27s | ❌ 违规 |
| **Condition 2 (5-Img Fusion: A + Combined + Skeleton A + Skeleton B + B)** | 5 张 | 306 词 | 23.97s | ❌ 违规 |
| **Condition 3 (4-Img Disentangled: A + Skeleton A + Skeleton B + B)** | 4 张 | 365 词 | 28.49s | ❌ 违规 |


### 提示词效果对比详情:

#### 🔹 Condition 1 (3-Img Baseline: A + Combined Skeleton + B)

```text
On <image1> (the source photograph of two people hugging in a green-screen studio), re-pose both persons so their bodies exactly match the dual-person interaction encoded in the combined skeleton of <image2>: the left figure in <image2> corresponds to the man in the light grey T-shirt and beige trousers of <image1>, and the right figure in <image2> corresponds to the woman in the striped T-shirt and black trousers of <image1>. Following the skeleton's geometry, the man's torso leans toward the woman with his head lowered to her shoulder height, his right arm draped over her back and his left hand resting on her side, while the woman's torso angles toward him with her head tilted into his shoulder, her right arm wrapped across his chest and her left hand placed on his upper arm, reproducing the close mutual proximity, torso contact, arm wraps and hand positions of the hug shown in <image2>. Preserve from <image1> each person's facial identity, hairstyle, clothing (the man's light grey T-shirt, beige trousers, red-and-green striped socks and beige sneakers; the woman's navy-and-white striped T-shirt, black trousers and blue-and-white sneakers), and the indoor green-screen studio background with its light panels and support trusses unchanged. Do not copy any clothing, pose, or identity from <image3>; use <image3> only as context for the interaction. Keep the camera viewpoint, framing, scale, and the green floor and backdrop of <image1> identical, and update shadows and highlights on both bodies to remain consistent with the studio lighting after the pose change, with anatomically coherent joints, natural weight distribution, and feet planted on the green floor according to the skeleton's stance.
```

#### 🔹 Condition 2 (5-Img Fusion: A + Combined + Skeleton A + Skeleton B + B)

```text
On <image1>, perform a dual-person pose transfer using the skeleton guides <image2>, <image3>, and <image4>, re-posing the two people currently hugging in the center of the green-screen studio to exactly match the skeleton configurations. The person on the left in <image1> (short black hair, light grey T-shirt, beige trousers, checkered sneakers with red-striped socks) must adopt the pose of the left blue skeleton in <image3>: torso angled, one arm bent across the chest, legs slightly staggered with the back foot pointed outward, head turned toward the companion with a slight downward tilt. The person on the right in <image1> (black hair tied in a bun, blue-and-white striped T-shirt, black trousers, white sneakers with teal soles) must adopt the pose of the right red skeleton in <image4>: body leaning into the partner, one arm wrapped around the partner's upper back/shoulder with the hand resting on the far shoulder, the other arm bent across the torso with the hand placed on the partner's side, legs in a staggered stance with one foot crossed behind. The combined spatial arrangement, interaction distance, and mirror placement of the two skeletons in <image2> must be reproduced exactly, with the two figures standing face-to-face at the same center-ground position on the green floor, arms crossed over each other's backs and shoulders so the two bodies overlap in a mutual embrace. Gaze direction follows <image5>'s interaction: each person looks toward the other's face, eyes aligned on the companion's eyes. Preserve from <image1> both individuals' facial identities, hairstyles, clothing, footwear, the green-screen backdrop with curved green curtain, ceiling lights, light stands and metal truss, and the even studio lighting, with no identity swap and no clothing taken from <image5>. Shadows on the green floor must update to match the new limb positions while remaining consistent with the overhead studio lighting. Output must not mention <image5>.
```

#### 🔹 Condition 3 (4-Img Disentangled: A + Skeleton A + Skeleton B + B)

```text
On <image1> (the source photograph of two people hugging in a green-screen studio), re-pose the two people so their body configurations exactly match the two isolated skeletons in <image2> (person 1, the man in the light gray T-shirt) and <image3> (person 2, the woman in the striped T-shirt), while using the interaction layout of <image4> only as a reference for mutual spatial proximity, torso contact, arm wrapping, and hand placement, and never copying clothing, identity, face, or background from <image4>. Person 1 must adopt the skeleton pose in <image2>: body leaning forward and tilted toward the partner, one arm raised and wrapped over the partner's shoulder and neck with the hand resting on the far shoulder, the other arm extended across the partner's back with the hand placed on the opposite side, head tilted inward toward the partner, legs bent with the weight shifted onto the front foot, and one foot planted flat while the other foot angles outward. Person 2 must adopt the skeleton pose in <image3>: torso bent forward and tilted toward the partner, one arm reaching across the partner's back with the hand resting on the partner's far side, the other arm bent with the hand placed on the partner's upper arm/shoulder, head angled upward toward the partner's face, weight on the rear leg with the other leg extended forward, and the standing leg nearly straight with the foot angled outward. The two bodies must maintain the close face-to-face contact of the hug shown in <image4>: chests and hips within arm's reach, torsos pressed together, arms interlocked around each other's shoulders and backs, and hands visibly wrapping the partner as described. Preserve from <image1> each person's facial identity, hairstyle, hair color, clothing (the man's light gray T-shirt, light beige pants, striped socks, and beige sneakers; the woman's blue-and-white striped T-shirt, black pants, and white-and-blue sneakers), body proportions, and the entire green-screen studio background including the green curtains, green floor, lighting fixtures, and camera rig unchanged. Do not perform any identity swap; facial features must remain exactly those of the two people in <image1>. Update shadows and highlights on the bodies to remain consistent with the studio lighting while matching the new poses.
```

---

## 样本 2: Sample 2 (backhug02 - back hug)

- **Pair ID**: `test_pair02_backhug02_cam64_000101_000001`
- **动作类型**: `backhug02`

| 实验组别 | 输入图数 | 生成词数 | 耗时(s) | 目标图泄露违规 |
| :--- | :--- | :--- | :--- | :--- |
| **Condition 1 (3-Img Baseline: A + Combined Skeleton + B)** | 3 张 | 329 词 | 23.82s | ✅ 通过 |
| **Condition 2 (5-Img Fusion: A + Combined + Skeleton A + Skeleton B + B)** | 5 张 | 337 词 | 23.8s | ❌ 违规 |
| **Condition 3 (4-Img Disentangled: A + Skeleton A + Skeleton B + B)** | 4 张 | 338 词 | 22.98s | ❌ 违规 |


### 提示词效果对比详情:

#### 🔹 Condition 1 (3-Img Baseline: A + Combined Skeleton + B)

```text
On <image1>, re-pose the two women to match the dual-person skeleton configuration in <image2>, transferring only the body pose and interaction from <image2> while preserving every identity attribute from <image1>. The woman in the grey ribbed T-shirt and black cargo pants (front-left figure in <image1>) and the woman in the white printed T-shirt and grey trousers (rear figure in <image1>) must keep their exact facial identities, hairstyles (both with dark hair tied back), clothing, footwear (dark sneakers with white soles on the front woman, light beige sneakers on the rear woman), and the green-screen studio background with bright rectangular light panels and metal support rails exactly as in <image1>. Using <image2> as the authoritative pose blueprint, place the front woman into a forward-leaning bent-forward posture with her torso tilted about 45 degrees forward, knees bent, and her left arm extended downward and outward away from the body with fingers spread, exactly matching the blue skeleton chain in <image2>. Place the rear woman directly behind her in a close back-hug configuration, torso pressed against the front woman's back, one arm wrapped forward around the front woman's chest with the hand resting on the front woman's far side, head positioned just above the front woman's shoulder and tilted downward to face her partner's side of the face, matching the red skeleton chain in <image2>. Enforce the physical constraints encoded in the skeleton: the two bodies share hip-level proximity with torso contact, the rear woman's wrapping arm crosses the front woman's upper chest, the front woman's supporting arm reaches down to balance the leaned-forward weight, and all limb angles, joint bends, and head orientations follow the skeleton joints precisely. Do not copy any clothing, pose, or appearance from the photograph referenced as the target; do not mention the third image. Preserve the green floor, green curtain backdrop, lighting fixtures, and spatial layout of <image1> unchanged, and maintain consistent studio lighting and natural contact shadows under both women's feet on the green floor.
```

#### 🔹 Condition 2 (5-Img Fusion: A + Combined + Skeleton A + Skeleton B + B)

```text
On <image1> (canvas), re-pose the two existing women to match the dual-person pose configuration defined by the skeletons in <image2>, <image3>, and <image4>, using <image5> only as an interaction reference for the back-hug topology and never copying its clothing, identity, or appearance. Keep both individuals' facial identities, hairstyles, garments, and the green-screen studio background from <image1> exactly as they are: the left woman retains her grey ribbed T-shirt, black cargo pants, and dark sneakers, and the right woman retains her white T-shirt with faint script print, grey pants, and white sneakers. Following the combined skeleton in <image2>, place the right woman (person 2, white T-shirt) behind the left woman (person 1, grey T-shirt) in close torso contact, wrapping her arms around person 1's shoulders and upper chest in a back-hug, with her head tilted down and gazing at person 1's face, while person 1 leans forward at roughly a 45-degree bend at the waist, torso tilted forward and parallel to the ground, with her own arms extended outward to both sides away from the body, palms open and fingers spread, exactly matching the arm angles in <image3> for person 1 and the arm angles in <image4> for person 2. Person 1's head stays upright and turned slightly toward the left as in <image1>, gaze directed forward-left, while person 2's head aligns behind and above person 1's shoulder, looking down at person 1. Weight distribution follows the skeletons: both figures' legs bent with feet planted on the green floor, person 1's knees softly flexed and person 2's legs offset behind to support the combined weight. Update all clothing wrinkles, fabric tension at the shoulders and elbows, and body shadows to respond naturally to the new bent-forward posture and mutual contact, with shadows on the green floor consistent with the overhead studio lighting in <image1>. Do not alter either woman's face, skin tone, hairstyle, clothing, footwear, or the green curtain backdrop, lighting fixtures, and metal support pole of <image1>; no identity or wardrobe element may be taken from <image5>.
```

#### 🔹 Condition 3 (4-Img Disentangled: A + Skeleton A + Skeleton B + B)

```text
On <image1>, re-pose the two existing people into the mutual back-hug configuration defined by the skeleton pair <image2> (left person) and <image3> (right person), using <image4> only as a visual reference for the interaction layout. Transfer the left person's body configuration from <image2>: forward-leaning bent torso, both arms extended downward and outward away from the body with open hands, legs bent with knees flexed and feet planted apart, head tilted forward and down. Transfer the right person's body configuration from <image3>: upright leaning stance with torso inclined, one arm extended downward and outward with an open hand, legs in a staggered standing position with one foot slightly forward, head oriented toward the partner. Combine these into a coherent back-hug interaction matching <image4>: the right person stands close behind the left person, wrapping both arms around the left person's chest and shoulders from behind with hands gripping the upper arms, while the left person bends forward under the embrace and the right person leans forward over the partner's back. Enforce strict spatial proximity and torso contact: the right person's hip and thigh contact the left person's back, the wrapping arms press against the left person's chest, and the left person's forward lean creates a tight coupled embrace with minimal gap between torsos. Preserve from <image1> each person's facial identity, hairstyle, hair color, skin tone, and full clothing without any identity swap: the left person keeps the grey short-sleeve top, black cargo pants, and dark sneakers; the right person keeps the white short-sleeve T-shirt, grey trousers, and white sneakers. Preserve the green-screen studio background from <image1> completely unchanged, including the green curtain backdrop, green floor, ceiling light panels, and metal support pole. Match lighting direction and color temperature to <image1>'s even studio illumination, and cast consistent contact shadows beneath both people's feet on the green floor. Do not copy any clothing, identity, or appearance from <image4>; do not mention <image4> in the edit. Keep both bodies anatomically coherent with natural joint bending and clothing wrinkles responding to the new pose.
```

---

## 样本 3: Sample 3 (dance02 - dynamic dance)

- **Pair ID**: `test_pair02_dance02_cam4_000150_000011`
- **动作类型**: `dance02`

| 实验组别 | 输入图数 | 生成词数 | 耗时(s) | 目标图泄露违规 |
| :--- | :--- | :--- | :--- | :--- |
| **Condition 1 (3-Img Baseline: A + Combined Skeleton + B)** | 3 张 | 286 词 | 18.87s | ❌ 违规 |
| **Condition 2 (5-Img Fusion: A + Combined + Skeleton A + Skeleton B + B)** | 5 张 | 317 词 | 22.19s | ❌ 违规 |
| **Condition 3 (4-Img Disentangled: A + Skeleton A + Skeleton B + B)** | 4 张 | 270 词 | 19.48s | ✅ 通过 |


### 提示词效果对比详情:

#### 🔹 Condition 1 (3-Img Baseline: A + Combined Skeleton + B)

```text
On <image1> (canvas), re-pose the two women to match the dual-person interaction configuration defined by the combined pose skeleton in <image2>, using <image3> only as a reference for the target interaction while never copying clothing or appearance from <image3>. The red skeleton in <image2> corresponds to the woman on the left of <image1> (white T-shirt, grey trousers), and the blue skeleton corresponds to the woman on the right (grey T-shirt, black trousers); transfer both skeletons' body poses, limb angles, and head orientations onto the two people in <image1>. Reconstruct the embrace: the woman in the white T-shirt raises both arms to wrap around the other woman's upper back and shoulders, with her hands resting on the far shoulder blades, while the woman in the grey T-shirt leans her torso forward and wraps her arms around the other's waist and sides, hands meeting at the opposite waist, exactly as the skeleton shows with arms crossed at chest and waist level. The two bodies must be in close physical proximity with torsos tilted toward each other, hips angled inward, and legs positioned in the staggered stance shown by the skeletons, feet firmly planted on the green floor with visible contact shadows consistent with the studio lighting. Preserve each person's facial identity, hairstyle (dark hair in a bun), clothing (white T-shirt with grey trousers and light sneakers on the left woman; grey T-shirt with black cargo trousers and dark sneakers on the right woman), and the indoor green-screen studio background with curtains, light panels, and metal truss completely unchanged from <image1>. Do not alter faces, do not swap identities, do not adopt any garment, color, or appearance from <image3>, and keep lighting, shadows, and camera framing identical to <image1>.
```

#### 🔹 Condition 2 (5-Img Fusion: A + Combined + Skeleton A + Skeleton B + B)

```text
On <image1> (canvas), re-pose the two women in the green-screen studio to match the dual-person interaction defined by the pose guides, using <image2> as the overall combined skeleton for spatial distance, body pairing and dance embrace configuration, using <image3> as the exact joint guide for the person on the left, and using <image4> as the exact joint guide for the person on the right, with the true interaction, torso contact, gaze direction and hand placement cross-referenced from the target photograph <image5> (used only as an interaction reference, never copied for clothing or identity). Reposition the two women into a close face-to-face dance embrace: the left woman (white T-shirt, grey trousers) tilts her torso toward her partner, raises one arm to grip the partner's shoulder and extends her other arm across to the partner's waist, with her head turned toward her partner's face and her feet planted in a staggered stance with one leg bent; the right woman (grey ribbed top, black trousers) mirrors the embrace with her arms wrapped around the partner's shoulders and back, her head turned toward the partner, and her legs in a corresponding staggered stance, preserving the exact limb angles, joint bends, head orientation and hand-contact points of <image3> and <image4> and the inter-person spacing of <image2>. Preserve both women's facial identities, hairstyles (dark hair tied in buns), clothing (left: white short-sleeve T-shirt, grey trousers, white sneakers; right: grey ribbed short-sleeve top, black trousers, dark sneakers) and body proportions exactly as in <image1>. Preserve the entire green-screen studio background of <image1> unchanged, including the green curtain backdrop, green floor, overhead lighting panels and metal support truss. Re-render shadows on the green floor consistent with the new pose while keeping the same soft overhead lighting direction as <image1>. Do not copy any clothing, identity or appearance from <image5>. The output must show the same two individuals from <image1> in the new embrace pose only.
```

#### 🔹 Condition 3 (4-Img Disentangled: A + Skeleton A + Skeleton B + B)

```text
On <image1> (canvas), re-pose the two people into the dual-person dance interaction defined by the pair of skeletons <image2> (left person, person 1) and <image3> (right person, person 2), using <image1> only as the reference for mutual interaction as it appears in the paired target photograph: person 1's body configuration follows the skeleton in <image2>, person 2's body configuration follows the skeleton in <image3>, and the two skeletons' relative positioning encodes the dance pose (dance02): the two stand in close proximity facing each other, with torso contact, person 1's arms wrapped around person 2's upper back and shoulder area, person 2's arms reaching around person 1's waist and back, hands placed on each other's backs, legs angled toward one another with feet planted on the green floor, bodies tilted slightly inward as they press together mid-dance. Transfer only pose and spatial arrangement from the skeletons; do not copy any clothing, identity, face, hair, or background element from the target photograph. Preserve from <image1> each person's facial identity, hairstyle (both with dark hair tied back in a low bun), clothing (person 1 in white T-shirt, gray trousers, light gray sneakers; person 2 in gray ribbed T-shirt, black trousers, dark sneakers), and the entire green-screen studio background with green floor, green draped curtains, metal support truss, and bright panel lights. Adapt the re-posed bodies' clothing wrinkles, fabric tension, and shadows to the new pose while keeping the same garments, and maintain consistent lighting from the overhead studio panels, casting natural contact shadows on the green floor beneath both people's feet. Keep the camera viewpoint, framing, and all background elements of <image1> unchanged.
```

---
