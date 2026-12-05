# 16-test · 提示词与实验配置

**实验目录**：`/home/shangguanrz/project/pic-edit/experiments/16-test`
**任务**：把 A 图人物的姿态换成 B 图人物的姿态，保持 A 的体型 / 外貌 / 服装 / 背景 / 面部完全不变，只改肢体动作；B 手中的篮球要出现在结果里。
**素材**：
- A = `source/p-A/f2ce3842f4dcda48ddce7e78f4ff5835.jpg`（1280×2196，中年男士，深蓝西装+眼镜，黄昏雨天城市街道）
- B = `source/p-B/d8898693ef1e7672c739335de57ef44c.jpg`（1294×1279，年轻男士，托球姿势，白影棚+蓝紫几何色块）

**已确认的六条口径**
1. 拼接：**只有 DeepGen 用左右拼接**（左 A 右 B），输出再裁剪回 A 的尺寸；Qwen 直接用多图输入，不拼接。
2. 条件口径**不统一**：无 adapter 组**只给参考图 + 提示词**，不给任何几何条件；有 adapter 组提供 SMPL-X / depth 等条件（可多于三类）。
3. **篮球要出现**。
4. 输出用 **A 的尺寸与构图**。
5. 本次**不跨体型**（A、B 体型相近）。
6. adapter 用最新权重。

---

## 16 组矩阵

| # | 配置 | 语言 | 提示词 | 图像输入 | 几何条件 |
|---|---|---|---|---|---|
| 1 | DeepGen 基干 | 中 | 简易 | 左A右B 拼接图 | 无 |
| 2 | DeepGen + adapter | 中 | 简易 | A | SMPL-X / depth / 等 |
| 3 | Qwen-2.1 基干 | 中 | 简易 | [A, B] 多图 | 无 |
| 4 | Qwen + adapter | 中 | 简易 | A | SMPL-X / depth / 等 |
| 5–8 | 同上 | 中 | **复杂** | 同上 | 同上 |
| 9–12 | 同上 | 英 | 简易 | 同上 | 同上 |
| 13–16 | 同上 | 英 | **复杂** | 同上 | 同上 |

**权重**
- DeepGen + adapter → `experiments/iper_v6_native_20k_v1/checkpoint_last.pt`
- Qwen + adapter → `experiments/qwen21_iper_body/full_20k/checkpoint_last.pt`

> ⚠️ 说明：文件时间上最新的是 `experiments/qwen21_hi4d_dual/single_hug_overfit/checkpoint_last.pt`（9/29 14:48），
> 但它是 **Hi4D 双人拥抱的单样本过拟合**，与本次**单人 A→B 姿态迁移**任务不匹配。
> 故 Qwen 侧采用任务匹配的 iPER 20k。若你确实要用 Hi4D 那个，告诉我即可替换。

---

# 中文提示词

## 中文 · 简易

```
将图一人物的姿态改为图二人物的姿态，并让他手中托起一个篮球，同时保持图一人物的外貌、体型、服装、面部和背景完全不变。
```

## 中文 · 复杂

```
图一是要保留的人物，图二是姿态参考。

请生成一张新图像。画面主体仍然是图一中的那位男士，他的脸型、五官、眼镜、发型、肤色、年龄和体型，以及他身上穿的深蓝色西装外套、白色衬衫、深色领带、浅灰色西裤和黑色皮鞋，还有他手腕上的手表，都必须与图一完全一致，分毫不变。人物的长相和身材不能被替换成图二中的任何人。

只改变肢体动作，动作对齐图二的姿势：画面左侧的手臂自然下垂于身侧、手指微微张开；画面右侧的手臂抬起至胸口高度、肘部弯曲、手掌向上托举；双腿分开站立，重心均匀落在双脚上；头部略微上扬。

画面右侧那只抬起的手中托着一个橙色的篮球，球体完整、表面有清晰的黑色纹路，悬在手掌上方。

背景必须保持图一原样：黄昏雨天的城市街道、远处的建筑轮廓、路边的树木、湿滑地面上的灯光倒影，全部不要改动。画面的构图、景别、人物在画面中的大小与位置、镜头视角、光照方向和整体色调，也都保持图一原样。

不要引入图二中的其他任何元素——不要白色影棚背景，不要蓝紫色几何色块，不要图二的黑色高领毛衣、白色背带和格纹裤。不要让人物变胖、变瘦或改变年龄，不要改变他的面部特征，不要更换他的服装。
```

---

# English prompts

## EN · Simple

```
Change the pose of the person in image 1 to match the pose of the person in image 2, and have him hold up a basketball in one hand, while keeping the person's appearance, body shape, clothing, face and background from image 1 completely unchanged.
```

## EN · Complex

```
Image 1 shows the person to preserve. Image 2 shows the pose to adopt.

Generate a new image. The subject is still the man from image 1: his face shape, facial features, glasses, hairstyle, skin tone, age and body build, together with his dark blue suit jacket, white shirt, dark tie, light grey trousers, black leather shoes and the watch on his wrist, must remain exactly as in image 1. Do not replace his face or his body with anyone from image 2.

Change only the body posture, matching the pose in image 2: the arm on the left side of the frame hangs relaxed at his side with the fingers slightly open; the arm on the right side of the frame is raised to chest height, elbow bent, palm facing upward. Both legs stand apart with the weight evenly on both feet, and the head is tilted slightly up.

A complete orange basketball with clear dark seams rests above the palm of the raised hand, on the right side of the frame.

The background must stay exactly as in image 1: the city street on a rainy dusk, the distant buildings, the roadside trees and the reflections of the street lights on the wet ground must all remain untouched. The framing, crop, the person's size and position within the frame, the camera angle, the lighting direction and the overall colour grading must also stay as in image 1.

Do not introduce any other element from image 2 - no white studio backdrop, no blue and purple geometric shapes, no black turtleneck, no white suspenders and no plaid trousers. Do not make the man thinner or heavier or change his age. Do not alter his facial features. Do not change his clothing.
```

---

## 提示词设计说明

**简易版只有一句**。它同时承担两个作用：测「仅凭最小指令能否完成」，以及测模型对**图序约定**（图一 = 外貌来源、图二 = 姿态参考）的理解。

**复杂版分五段**，对应五个独立约束维度：

| 段 | 约束 | 设计意图 |
|---|---|---|
| 1 | 人物身份与服装逐项列名 | 比「保持外貌不变」更可执行，减少身份漂移 |
| 2 | 姿态描述写死（手/腿/头位置） | 上一轮实测：把肢体位置写死能显著提升姿态对齐 |
| 3 | **篮球** | 单独成段，避免与姿态描述混在一起被忽略 |
| 4 | 背景与构图逐项列名 | 防止抄图二的影棚背景 |
| 5 | 负向清单 | 逐条排除图二的元素 |

**篮球单独成段是刻意的**：上一轮的双人实验发现，模型会把「接触/物体」这类要求降级成最容易满足的形式。把球单独拎出来、并给出颜色与纹路的具体描述，能提高它真正出现的概率。

**第 5 段刻意没有禁掉篮球**——因为篮球是本次要求出现的元素，只禁掉图二的背景与服装。
