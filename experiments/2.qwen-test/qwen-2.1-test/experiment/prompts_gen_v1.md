# 跨体型重定向 · 提示词设计（gen_v1）

约定：**image 1 = 外貌来源 A（偏大体型）**，**image 2 = 姿态参考 B（偏瘦）**。

每条提示词 = 角色标注 + 逐对姿态描述（肢体位置写死）+ 保留条款。

## 统一保留条款（KEEP）

```text
Strictly keep the outfit, accessories and personal items that the person in image 1 is wearing, exactly as they are — do not copy the clothing worn by the person in image 2. If image 1 contains other people or bystanders, ignore them completely and render only the main subject.
```

## 逐对提示词

### `hard_01`

```text
Image 1 shows the person whose appearance must be kept. Image 2 shows the pose to adopt. Produce a full-length studio photograph of the woman from image 1, keeping her exact face, hairstyle, skin tone, clothing and above all her own full-figured body shape. Place her in the standing pose of the man in image 2: upright and square to the camera, both forearms folded horizontally across the chest with the elbows held out, shoulders relaxed, head level and facing straight at the viewer, both feet planted firmly on the floor about shoulder-width apart. Use the plain light-grey seamless studio backdrop and the head-to-toe framing of image 2. She must remain herself — do not slim, stretch or replace her body with the man's build. Strictly keep the outfit, accessories and personal items that the person in image 1 is wearing, exactly as they are — do not copy the clothing worn by the person in image 2. If image 1 contains other people or bystanders, ignore them completely and render only the main subject.
```

### `hard_02`

```text
Image 1 shows the person whose appearance must be kept. Image 2 shows the pose to adopt. Produce a full-length studio photograph of the woman from image 1, preserving her exact face, hair, skin tone, outfit and her own fuller figure. Apply the pose of the man in image 2: standing upright and facing the camera, arms crossed over the chest with the forearms stacked and the hands tucked near the opposite elbows, legs straight with the feet close together and pointing slightly outward, head facing forward with a calm expression. Keep the light neutral-grey studio background and the whole-body framing of image 2. Do not change her body proportions to match the slimmer man. Strictly keep the outfit, accessories and personal items that the person in image 1 is wearing, exactly as they are — do not copy the clothing worn by the person in image 2. If image 1 contains other people or bystanders, ignore them completely and render only the main subject.
```

### `hard_03`

```text
Image 1 shows the person whose appearance must be kept. Image 2 shows the pose to adopt. Produce a full-length photograph of the woman from image 1, keeping her face, hair, skin tone, clothing and her own rounded body shape unchanged. Place her in the pose of the woman in image 2: the body turned roughly thirty-five degrees to her own right, the left hand lifted so the fingers touch her chin, the right arm folded across the waist, head tilted slightly down and to one side, the right leg stepped a little forward with the weight settled on the back leg, feet together. Reproduce the bright-white interior with the large pink wall artwork behind her, in the same full-length framing as image 2. She must keep her own figure — do not give her the slimmer woman's body. Strictly keep the outfit, accessories and personal items that the person in image 1 is wearing, exactly as they are — do not copy the clothing worn by the person in image 2. If image 1 contains other people or bystanders, ignore them completely and render only the main subject.
```

### `hard_04`

```text
Image 1 shows the person whose appearance must be kept. Image 2 shows the pose to adopt. Produce a full-length photograph of the person from image 1, preserving her face, hair, skin tone, clothing and above all her own heavier build. Apply the pose of the woman in image 2: standing with both arms raised above shoulder height, elbows bent outward and hands lifted to about head level, chest open and shoulders back, legs set in a wide confident stance with both feet planted well apart, head straight and looking at the camera. Keep the rustic brick archway setting and the full-length framing of image 2. Do not slim her body down or copy the other woman's physique. Strictly keep the outfit, accessories and personal items that the person in image 1 is wearing, exactly as they are — do not copy the clothing worn by the person in image 2. If image 1 contains other people or bystanders, ignore them completely and render only the main subject.
```

### `hard_05`

```text
Image 1 shows the person whose appearance must be kept. Image 2 shows the pose to adopt. Produce a full-length photograph of the woman from image 1, keeping her exact face, hair, skin tone, costume and her own full-figured body shape. Place her in the pose of the woman in image 2: standing with her back turned to the camera, torso upright and shoulders back, the head rotated back over her right shoulder so she looks straight at the viewer, the right arm lifted slightly away from the body, the legs straight and close together. Keep the ornate doorway setting and the head-to-toe framing of image 2. Preserve her costume exactly and do not replace her body with the slimmer woman's figure. Strictly keep the outfit, accessories and personal items that the person in image 1 is wearing, exactly as they are — do not copy the clothing worn by the person in image 2. If image 1 contains other people or bystanders, ignore them completely and render only the main subject.
```

### `medium_01`

```text
Image 1 shows the person whose appearance must be kept. Image 2 shows the pose to adopt. Produce a full-length photograph of the large-built person from image 1, keeping their face, hair, skin tone, clothing and their own heavy build. Apply the standing pose of the man in image 2: standing upright and facing the camera, both hands slipped into the front trouser pockets, shoulders relaxed and slightly forward, legs straight with the feet planted comfortably apart. Keep the stone-wall outdoor setting and the full-length framing of image 2. Do not change their body proportions to the other man's. Strictly keep the outfit, accessories and personal items that the person in image 1 is wearing, exactly as they are — do not copy the clothing worn by the person in image 2. If image 1 contains other people or bystanders, ignore them completely and render only the main subject.
```

### `medium_02`

```text
Image 1 shows the person whose appearance must be kept. Image 2 shows the pose to adopt. Produce a full-length photograph of the woman from image 1, preserving her face, hair, skin tone, clothing and her own rounded figure. Place her in the pose of the woman in image 2: standing squarely facing the camera, the left hand resting on her hip with the elbow out, the right arm hanging relaxed with a slight bend, the right leg stepped forward and slightly bent with the weight carried on the back leg, head straight with the chin level. Keep the dark leafy setting and the full-length framing of image 2. She must remain full-figured — do not adopt the slimmer woman's body. Strictly keep the outfit, accessories and personal items that the person in image 1 is wearing, exactly as they are — do not copy the clothing worn by the person in image 2. If image 1 contains other people or bystanders, ignore them completely and render only the main subject.
```

## 消融组（极简提示词，用于验证显式约束的价值）

### `hard_05__minimal`  （配对：hard_05）

```text
Change the pose of the person in image 1 to match the pose of the person in image 2.
```

### `medium_01__minimal`  （配对：medium_01）

```text
Change the pose of the person in image 1 to match the pose of the person in image 2.
```
