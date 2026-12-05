# Hi4D 算力独占极限测速报告：BF16 vs Q4_K_M (5图输入)

**评测时间**: 2026-10-21 17:04:59

**测试条件**: 单卡算力 100% 独占（无任何并发训练与后台进程），输入 5 张 512×512 图像

---

## 1. 核心极限性能速查

| 关键性能指标 | 原版 BF16 (HuggingFace) | 量化版 Q4_K_M (llama.cpp MTP) | 优势对比 |
| :--- | :---: | :---: | :--- |
| **写一个提示词最少耗时 (Min)** | **14.8 秒** | **2.33 秒** | Q4 胜出 |
| **3 次实测平均总耗时 (Avg)** | 15.26 秒 | 2.34 秒 | - |
| **平均生成吞吐速度** | 30.6 tok/s | 187.0 tok/s | - |
| **显存峰值占用** | **19.31 GiB** | **8.6 GiB** | **Q4 节省 10.7 GiB 显存 (-55.5%)** |
| **平均输出 Token 数** | 467.7 tokens | 438.0 tokens | Q4 描摹细节更长 |

---

## 2. 最快单次生成质量节选

### 🔹 BF16 最快单次生成提示词:

```text
On <image1>, re-pose the two people into the hug interaction defined by the skeleton guides, using <image5> as the semantic reference for true interaction while never copying its identity, clothing, or appearance. The left person (the man in the light gray T-shirt and beige pants) must adopt the exact pose from <image3>: body angled toward the right, head tilted downward and to the right with a smile, right arm raised and wrapped over the partner's shoulder, left arm extended across the partner's mid-torso with hand placed on their back, legs in a staggered stance with knees slightly bent and weight shifted inward. The right person (the woman in the striped shirt and black pants) must adopt the exact pose from <image4>: torso leaning into the man, head turned to the left toward his face, right arm reaching up and around his neck/shoulder, left arm bent with hand resting on his upper arm, legs in a complementary staggered stance leaning toward him. The combined configuration must match <image2>: the two skeletons at close proximity with arms interlocked, torsos in contact, heads near each other with the man's cheek against the woman's head, and the woman's body tilted toward the man's. Keep the two individuals' facial identities, hairstyles, clothing (light gray T-shirt, beige pants, red-white-black striped socks, checkered sneakers on the man; navy-and-white striped T-shirt, black pants, navy sneakers with white soles on the woman), and the green-screen studio background with curtains, light panels, and support stands from <image1> completely unchanged. Torso contact must read as a genuine embrace: the man's chest near the woman's shoulder, the woman's weight pressing into the man, both with consistent contact shadows on the green floor. Gaze directions: the man looks down toward the woman's head, the woman looks toward the man's face. Preserve the spatial arrangement from <image1>: the man on the left, the woman on the right. Lighting, color temperature, and floor shadows must remain consistent with <image1>'s studio illumination.
```

### 🔹 Q4_K_M 最快单次生成提示词:

```text
On <image1> (the source photograph of two people hugging in a green-screen studio), re-pose the two existing individuals so their bodies match the dual-person skeleton configuration in <image2>, using <image3> as the exact joint guide for person 1 (the person on the left, wearing the light gray T-shirt, light beige trousers, red-green striped socks, and beige sneakers) and <image4> as the exact joint guide for person 2 (the person on the right, wearing the blue-white striped T-shirt, black trousers, and white-blue sneakers). Following the combined skeleton in <image2>, person 1 stands on the left side facing rightward toward the center, and person 2 stands on the right side facing leftward, with the two positioned at the same close interaction distance as the skeleton shows. Following <image3>, person 1's arm joints bend upward toward the right so that person 1's right arm reaches across and wraps around person 2's shoulder and neck, while person 1's left arm extends toward person 2's waist. Following <image4>, person 2's arm joints bend upward so that person 2's near arm wraps around person 1's neck and shoulder, and person 2's other arm rests on person 1's back, recreating the mutual embrace topology of the target reference (hug00): torsos in close contact, arms interlocked around each other's shoulders and backs, heads tilted toward each other with gazes directed at one another, and each person's feet planted at the skeleton's stance angles. Preserve from <image1> both individuals' facial identities, hairstyles, clothing, shoes, and the green-screen studio background with its lighting rigs completely unchanged; do not copy any clothing, identity, or background elements from the target photograph <image5>. The pose transfer must keep anatomically coherent joints, natural weight distribution, and consistent studio lighting on the re-posed bodies, with contact shadows on the green floor matching the existing overhead light direction.
```
