# iper_v6_native_finetune_v1/ —— V6 原生微调对照基线

## 实验目的
作为 V6 原生训练路线的微调对照基线，验证在原生（非 adapter 初始化）条件下的微调行为与产出，便于与 `iper_v6_native_20k_v1` 的长程训练结果对照。

## 里面有什么
- `checkpoint_best.pt`、`checkpoint_last.pt`：各约 1.59GB（两文件字节数一致，为同一训练快照的不同命名留存）。

## 关键结论
本目录只保留最终快照，无独立评测 JSON；其作为原生微调对照基线的定位与定量参照见 [../README.md](../README.md) 矩阵第 2 族（与 `iper_v6_native_20k_v1` 对照）。

## 与其他实验的关系
属于**技术线 1**"DeepGen V6 单人长程训练族"的对照基线，与 `iper_v6_native_20k_v1` 同线演进。
