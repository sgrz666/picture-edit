# Hi4D 3×3 消融实测对比报告：BF16 原生 vs GGUF Q4_K_M

**评测时间**: 2026-10-21 12:04:08

**硬件平台**: NVIDIA RTX 6000D (85GB VRAM)

---

## 1. 核心资源与性能汇总对比

| 维度指标 | 官方原版 BF16 (HuggingFace) | 社区量化版 Q4_K_M (llama.cpp MTP) | 差异 / 优化幅度 |
| :--- | :--- | :--- | :--- |
| **模型文件大小** | ~18.0 GB | **5.6 GB** | **体积压缩 68.9%** |
| **显存峰值占用** | ~23.5 GiB | **~8.60 GiB** | **显存节省 ~14.9 GiB (-63.4%)** |
| **9 样本平均端到端耗时** | 22.54 s | **28.35 s** | **提速 0.79× (耗时缩短 -25.8%)** |

---

## 2. 9 个样本组别耗时与字数详尽对比表

| 样本 | 实验组别 | BF16 耗时(s) | Q4 耗时(s) | 提速倍率 | BF16 词数 | Q4 词数 | Q4 目标图泄露 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Sample 1 (hug00 - front hug) | Condition 1 (3-Img Baseline | 19.27s | **24.60s** | **0.78×** | 268词 | 258词 | ❌ 违规 |
| Sample 1 (hug00 - front hug) | Condition 2 (5-Img Fusion | 23.97s | **29.94s** | **0.80×** | 306词 | 346词 | ❌ 违规 |
| Sample 1 (hug00 - front hug) | Condition 3 (4-Img Disentangled | 28.49s | **26.56s** | **1.07×** | 365词 | 306词 | ❌ 违规 |
| Sample 2 (backhug02 - back hug) | Condition 1 (3-Img Baseline | 23.82s | **26.08s** | **0.91×** | 329词 | 280词 | ❌ 违规 |
| Sample 2 (backhug02 - back hug) | Condition 2 (5-Img Fusion | 23.80s | **29.44s** | **0.81×** | 337词 | 309词 | ❌ 违规 |
| Sample 2 (backhug02 - back hug) | Condition 3 (4-Img Disentangled | 22.98s | **27.42s** | **0.84×** | 338词 | 306词 | ❌ 违规 |
| Sample 3 (dance02 - dynamic dance) | Condition 1 (3-Img Baseline | 18.87s | **28.23s** | **0.67×** | 286词 | 317词 | ❌ 违规 |
| Sample 3 (dance02 - dynamic dance) | Condition 2 (5-Img Fusion | 22.19s | **33.74s** | **0.66×** | 317词 | 386词 | ❌ 违规 |
| Sample 3 (dance02 - dynamic dance) | Condition 3 (4-Img Disentangled | 19.48s | **29.18s** | **0.67×** | 270词 | 300词 | ❌ 违规 |

---

## 3. 生成提示词质量与语义细节对比 (节选 Sample 1 5图方案)

### 🔹 原版 BF16 输出:

```text
On <image1>, perform a dual-person pose transfer using the skeleton guides <image2>, <image3>, and <image4>, re-posing the two people currently hugging in the center of the green-screen studio to exactly match the skeleton configurations. The person on the left in <image1> (short black hair, light grey T-shirt, beige trousers, checkered sneakers with red-striped socks) must adopt the pose of the left blue skeleton in <image3>: torso angled, one arm bent across the chest, legs slightly staggered with the back foot pointed outward, head turned toward the companion with a slight downward tilt. The person on the right in <image1> (black hair tied in a bun, blue-and-white striped T-shirt, black trousers, white sneakers with teal soles) must adopt the pose of the right red skeleton in <image4>: body leaning into the partner, one arm wrapped around the partner's upper back/shoulder with the hand resting on the far shoulder, the other arm bent across the torso with the hand placed on the partner's side, legs in a staggered stance with one foot crossed behind. The combined spatial arrangement, interaction distance, and mirror placement of the two skeletons in <image2> must be reproduced exactly, with the two figures standing face-to-face at the same center-ground position on the green floor, arms crossed over each other's backs and shoulders so the two bodies overlap in a mutual embrace. Gaze direction follows <image5>'s interaction: each person looks toward the other's face, eyes aligned on the companion's eyes. Preserve from <image1> both individuals' facial identities, hairstyles, clothing, footwear, the green-screen backdrop with curved green curtain, ceiling lights, light stands and metal truss, and the even studio lighting, with no identity swap and no clothing taken from <image5>. Shadows on the green floor must update to match the new limb positions while remaining consistent with the overhead studio lighting. Output must not mention <image5>.
```

### 🔹 Q4_K_M GGUF 输出:

```text
On <image1> (the source photograph of two people hugging in a green-screen studio), perform a dual-person pose transfer using the pose guides: <image2> is the combined dual-person skeleton defining the overall interaction layout and spatial distance between the two figures, <image3> is the isolated skeleton of the left person (person 1, the man) defining his exact arm and leg joint configuration, and <image4> is the isolated skeleton of the right person (person 2, the woman) defining her exact arm and leg joint configuration. Repose both individuals in <image1> to match the hug configuration shown by the skeletons: person 1 leans his torso toward person 2 with his arms wrapped around her back, one hand placed on her side, his legs crossed at the ankles and tilted inward, head turned toward her with eyes closed in a smiling expression; person 2 stands leaning into him with her right arm draped over his shoulder and her left hand resting on his upper arm/shoulder region, her torso angled toward him, legs positioned at a natural standing stance with one foot forward. Use <image2> to enforce the mutual interaction: the point of torso contact between the two bodies, the compressed distance between them, the direction of gaze between the two faces, and the placement of each hand on the other's body must follow the combined skeleton; use <image3> and <image4> to enforce each person's exact limb joint angles, limb lengths, and weight distribution without overlap confusion. Do not copy any clothing, identity, or appearance from <image5>; the identities, faces, hairstyles, clothing (person 1's light gray T-shirt, light beige pants, striped socks and beige sneakers; person 2's black-and-white striped T-shirt, black pants and dark sneakers), and the green-screen studio background with its lighting rigs must remain exactly as in <image1>, with no identity swap performed. Preserve the green backdrop, floor, lighting equipment, camera angle, and framing of <image1> unchanged; only the poses, body orientations, and hand placements of the two people change to match the skeleton guides, with anatomically coherent joints and natural clothing wrinkles responding to the new hugging pose.
```
