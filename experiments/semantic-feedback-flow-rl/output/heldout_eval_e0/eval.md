# 无反馈留出评测

共 2 个锁定条件。每组使用 seed 7345 和 20 步。
生成输入为原始指令、Source A 和目标姿态图。评分使用本地 SDPose、glintr100 和合格的 Source A 背景区域。

## 权重与汇总

Qwen 基座 manifest SHA256 12075ae6ef2eed213190c27893db7816893dcc409ba2094a6bd6b8a90db51139。

- Student使用Qwen 原始基座，策略版本 758bf9b23c9551b13b0c6de9acd8569c29c46a84851d1c53ea68a11829f261cf。

| 策略 | Body17 OKS | glintr100 余弦 | Source A 背景 | 手部合理性 |
|---|---:|---:|---:|---:|
| Student | 0.9596（2 组） | 0.8143（2 组） | 不可测（0 组） | 1.0000（1 组） |

## single-012

![single-012 对照图](groups/single-012/preview.png)

| 策略 | Body17 OKS | glintr100 余弦 | Source A 背景 | 手部合理性 |
|---|---:|---:|---:|---:|
| Student | 0.9979 | 0.8198 | 不可测 | 1.0000 |

背景支持状态 background_support_insufficient。

## dual-010

![dual-010 对照图](groups/dual-010/preview.png)

| 策略 | Body17 OKS | glintr100 余弦 | Source A 背景 | 手部合理性 |
|---|---:|---:|---:|---:|
| Student | 0.9212 | 0.8088 | 不可测 | 不可测 |

背景支持状态 background_support_insufficient。

E11 Native Adapter 协同评测待实机验证。
