# 单人跨体型重定向 · 能力测试集 v1

**任务定义**：输入两张图 —— **A 为外貌来源**（体型显著偏大），**B 为姿态参考**（体型偏瘦）。
期望输出：保留 A 的外貌/身份/体型，采用 B 的姿态。A 与 B 体型差异越大，任务越难。

**被测模型**：Qwen-Image-2.1（`sha 790c92633540aa0cb11d9abf19eb46d861714758`）

---

## 目录结构

```
data/
├── candidates/                    候选池（原始下载，未筛选）
│   ├── heavy/                     A 侧候选
│   ├── slim/                      B 侧候选
│   ├── contact_sheets/            缩略图拼版（人工筛选用，含 index 映射）
│   └── _rejected/                 已剔除素材（医学 / 历史 / 未成年人 / 非人像 / 双人）
└── testset/                       最终测试集
    ├── manifest.json              机器可读清单（配对 + 逐图尺寸 + 溯源 + 许可）
    ├── pair_preview_p1.png        配对预览（hard_01 ~ hard_04）
    ├── pair_preview_p2.png        配对预览（hard_05 / medium_01 / medium_02）
    ├── A_heavy/                   19 张外貌来源（PNG, 长边 1280）
    ├── B_slim/                    21 张姿态参考（PNG, 长边 1280）
    └── pairs/                     7 组冻结配对
        ├── hard_01/  A_source.png + B_target.png
        ├── hard_02/  ...
        ├── hard_05/
        ├── medium_01/
        └── medium_02/
```

## 配对清单

| 配对 | A（外貌 / 偏大） | B（姿态 / 偏瘦） | 难度 |
|---|---|---|---|
| `hard_01` | BigGirlsRock 走秀模特（半身） | 男性抱臂站立（全身） | 高 |
| `hard_02` | BigGirlsRock 走秀模特（半身） | 男性抱臂站立（全身） | 高 |
| `hard_03` | BigGirlsRock 红裙模特（3/4） | 女性侧身站立（全身） | 高 |
| `hard_04` | BigGirlsRock 白西装（3/4） | 女性双臂上举（全身） | 高 |
| `hard_05` | **万圣节装扮（全身含足部）** | 女性红裙回眸（3/4） | 高 |
| `medium_01` | **坐姿（全身，真实场景）** | 男性站立（全身） | 中 |
| `medium_02` | Toccara Jones 红毯（3/4） | 女性台阶站立（3/4） | 中 |

## 选取标准

**纳入**：
- 单人，无遮挡或轻微遮挡
- 目标人物占据画面主体
- 姿态可辨、四肢可见
- 长边 ≥ 1200px
- 自由许可（Wikimedia Commons）

**剔除**（共 30 个，见 `candidates/_rejected/`）：
- 医学照片（含裸露与病患影像）
- 历史猎奇照与医学插画
- **涉未成年人的裸露运动照**
- 非人像 / 多人 / 主体过小 / 面部特写

## 已知局限（重要）

1. **A 侧素材偏弱**：Wikimedia Commons 上「现代 + 全身 + 体型显著偏大 + 自由许可」的交集很少。
   除 `hard_05` 与 `medium_01` 外，A 侧多为**半身或 3/4 身裁切**，足部不可见。
   → 评测「下半身姿态迁移」时应优先使用 `hard_05` / `medium_01`。
2. **背景与光照未统一**：指标（PSNR/SSIM/LPIPS）对背景敏感，**必须配合人工核验**，
   不可只看全图指标——这与项目既有评测铁律一致。
3. **B 侧成员高度同质**：`hard_01` 与 `hard_02` 的 B 为风格相近的黑衣男性，姿势区分度偏低。
4. **社媒来源未纳入**：小红书 / 抖音 / 百度图片对程序化访问均有反爬（验证码 / `Forbid spider access`），
   需通过浏览器 CDP（真实登录态）获取，本轮未覆盖。

## 使用方式

```python
import json
from PIL import Image

man = json.load(open('data/testset/manifest.json'))
for p in man['pairs']:
    A = Image.open(p['A_path']).convert('RGB')   # 外貌来源
    B = Image.open(p['B_path']).convert('RGB')   # 姿态参考
    # 期望：输出保留 A 的外貌与体型，采用 B 的姿态
```

## 溯源与许可

所有素材来自 **Wikimedia Commons**（自由许可，多为 CC BY / CC BY-SA / 公有领域）。
逐张的许可名称、作者、来源见 `manifest.json` 的 `assets.*.attribution` 字段。
用于内部能力评测；若需对外发表，请按各图许可要求署名。
