# 无反馈留出评测

共 2 个锁定条件。每组使用 seed 7345 和 20 步。
生成输入为原始指令、Source A 和目标姿态图。评分使用本地 SDPose、glintr100 和合格的 Source A 背景区域。

## 权重与汇总

Qwen 基座 manifest SHA256 12075ae6ef2eed213190c27893db7816893dcc409ba2094a6bd6b8a90db51139。

- 基线使用LoRA SHA256 cae146aebe6b9e040c2a2fc700d8b34a26e22234863b1a4de6f325667c326d5f，策略版本 4df2af0a9a797b7caab46d0667d5db9d758514bb528de9521b0ae0a4497ebc4b。
- Student使用LoRA SHA256 fc81eeb118d2124f21290c7e1e89133ea7278b47a4e4f60a365174e9568217f0，策略版本 21211aa2d70d715da937de481d893a3176778df5386206629fc1c00e669d8d5d。

| 策略 | Body17 OKS | glintr100 余弦 | Source A 背景 | 手部合理性 |
|---|---:|---:|---:|---:|
| 基线 | 0.9699（2 组） | 0.8162（2 组） | 0.7754（2 组） | 1.0000（1 组） |
| Student | 0.9589（2 组） | 0.8120（2 组） | 0.7654（2 组） | 1.0000（1 组） |
| 配对差值（Student − 基线） | -0.0110（2 组） | -0.0042（2 组） | -0.0100（2 组） | 0.0000（1 组） |

## single-012

![single-012 对照图](groups/single-012/preview.png)

| 策略 | Body17 OKS | glintr100 余弦 | Source A 背景 | 手部合理性 |
|---|---:|---:|---:|---:|
| 基线 | 0.9979 | 0.8167 | 0.6735 | 1.0000 |
| Student | 0.9979 | 0.8203 | 0.6584 | 1.0000 |

背景支持状态 aligned。

## dual-010

![dual-010 对照图](groups/dual-010/preview.png)

| 策略 | Body17 OKS | glintr100 余弦 | Source A 背景 | 手部合理性 |
|---|---:|---:|---:|---:|
| 基线 | 0.9420 | 0.8156 | 0.8773 | 不可测 |
| Student | 0.9199 | 0.8037 | 0.8724 | 不可测 |

背景支持状态 aligned。

E11 Native Adapter 协同评测待实机验证。
